"""Check immutable inputs, rederive primary scores, index local failures."""

import json, os, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from tools.analysis.p4 import ROOT, audit, check, sha
from cytoweave.mechanism_comparison import assess


def verify():
    audit("freeze.json")
    audit("raw.json")
    pins = pd.read_table(ROOT / "docs/audit/k562-external-sources.tsv")
    for r in pins.itertuples():
        if "ReadCounts_Nascent" in r.file or "ReadCounts_Total" in r.file:
            check(sha(Path(os.environ["D"]) / "k562-external" / r.file) == r.sha256)
    meta = pd.read_csv("arms.csv")
    hashes = json.loads(Path("raw.json").read_text())
    check(
        {Path(f).name for f in hashes} == set(meta.file)
        and len(set(hashes.values())) == 55
    )
    for name, digest in [
        (
            "p120.csv",
            "8e0bf9e154d988c86e46c318acc0c40ee0c777346654d864c5219bcbd70c58f2",
        ),
        (
            "p180.csv",
            "c4f780b21b5b0b0d7d1974b0ad1245dd28cb954598813d12867f41d669d79af0",
        ),
    ]:
        check(sha(name) == digest)
    scores = pd.read_csv("scores.csv")
    retro = pd.read_csv("retro.csv")
    report = json.loads(Path("audit.json").read_text())
    with sqlite3.connect("failures.sqlite") as db:
        db.execute("DROP TABLE IF EXISTS cases")
        db.execute(
            "CREATE TABLE cases(sample TEXT,gene TEXT,observed REAL,forecast REAL,squared_loss_gap REAL,miss INTEGER,PRIMARY KEY(sample,gene))"
        )
        for sample, s in list(scores.groupby("gsm")) + [
            (f"{study}-{rep}", s) for (study, rep), s in retro.groupby(["study", "rep"])
        ]:
            f = pd.read_csv(sample + ".csv.gz", index_col=0)
            check(
                f.index.is_unique
                and len(s) == 11
                and s.model.is_unique
                and s.n.eq(len(f)).all()
            )
            if sample.startswith("GSM"):
                p = pd.read_csv(
                    "p120.csv" if s.arm.iloc[0].endswith("_2") else "p180.csv",
                    index_col=0,
                )
                np.testing.assert_allclose(
                    p.loc[f.index].values, f[p.columns].values, rtol=0, atol=1e-14
                )
            for r in s.itertuples():
                err = f[r.model] - f.y
                np.testing.assert_allclose(
                    [np.linalg.norm(err) / np.sqrt(len(f)), abs(err).mean()],
                    [r.rmse, r.mae],
                    atol=1e-12,
                )
            gap = (f.full - f.y) ** 2 - (f["last"] - f.y) ** 2
            np.testing.assert_allclose(gap, f.loss_gap, atol=1e-12)
            db.executemany(
                "INSERT INTO cases VALUES(?,?,?,?,?,?)",
                (
                    (
                        sample,
                        g,
                        float(y),
                        float(pred),
                        float(l),
                        int(m) if m is not None else None,
                    )
                    for g, y, pred, l, m in zip(
                        f.index,
                        f.y,
                        f.full,
                        gap,
                        f.get("miss", [None] * len(f)),
                        strict=True,
                    )
                ),
            )
        for table, df in [
            ("scores", scores),
            ("retrospective", retro),
            (
                "directions",
                pd.DataFrame(
                    report["cases"], columns=["task", "predicted", "reference"]
                ),
            ),
        ]:
            df.to_sql(table, db, if_exists="replace", index=False)
        print(
            db.execute(
                "SELECT count(*),sum(squared_loss_gap>0),sum(miss) FROM cases"
            ).fetchone()
        )
    # A compulsory abstention for two decompositions of every positive grid point.
    for k in np.geomspace(0.001, 10, 161):

        def path(d, l):
            f = 1 - np.exp(-(d + l) * np.array([1.0, 2.0, 4.0, 8.0]))
            return f[:3], f[3:]

        a, b = path(0.25 * k, 0.75 * k), path(0.75 * k, 0.25 * k)
        result = assess({"a": a, "b": b}, *a, closed=True)
        check(result["selected"] is None and len(result["compatible"]) == 2)
    print("P4 checks passed")


if __name__ == "__main__":
    verify()
