"""Independent read-only inputs, paired loss tables and case-level audit views."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pandas as pd
from cytoweave.response_baselines import alignment_test

if __package__:
    from .comparator_studies import paired_summary, OUT
    from .comparator_arc import fingerprint
else:
    from comparator_studies import paired_summary, OUT
    from comparator_arc import fingerprint


def read(name):
    return pd.read_table(OUT / (name + ".tsv"))


def check_fits():
    fits = {}
    for source in ("arc", "official"):
        with np.load(OUT / (source + "_frozen.npz")) as pred:
            meta = json.loads((OUT / (source + "_frozen.json")).read_text())
            if meta["digest"] != fingerprint(pred):
                raise ValueError("inconsistent frozen predictions")
            fits[source] = dict(
                digest=meta["digest"],
                alpha=meta["alpha"],
                mean_scale=meta["mean_scale"],
                annotation_scale=meta["annotation_scale"],
                no_overlap=",".join(meta["no_overlap"]),
            )
    return pd.DataFrame(fits).T.rename_axis("scale").reset_index()


def assemble():
    tables = {
        name: read(name)
        for name in (
            "arc_scores",
            "official_scores",
            "norman_scores",
            "norman_pairs",
            "ifn_scores",
            "ifn_fits",
            "norman_fits",
        )
    }
    tables["frozen"] = check_fits()
    rows = []
    gains = []

    def collect(task, panel, metric, w, refs):
        spec = dict(task=task, panel=panel, metric=metric)
        for ref in refs:
            rows.append(paired_summary(w, ref).assign(**spec))
            for m in w:
                if m == ref:
                    continue
                gains.append(
                    pd.DataFrame(
                        dict(
                            unit=w.index,
                            loss=w[m],
                            base_loss=w[ref],
                            gain=w[ref] - w[m],
                        )
                    ).assign(**spec, model=m, reference=ref)
                )

    norm = tables["norman_pairs"].set_index("perturbation")
    collect("Norman", "top1000", "L2", norm, ["additive_model", "scaled_additive"])
    a = tables["arc_scores"]
    for p, g in a.groupby("panel"):
        w = g.pivot(index="perturbation", columns="model", values="mse")
        if w.shape != (100, 8):
            raise ValueError("test operations")
        collect("H1", p, "MSE", w, ["pooled", "zero", "scaled_mean"])
    official = tables["official_scores"]
    wide = official.pivot(index="perturbation", columns="model", values="mae")
    if wide.shape != (100, 9) or set(wide.index) != set(a.perturbation):
        raise ValueError("cell-eval comparison")
    collect("H1-cell-eval", "all", "MAE", wide, ["official_mean"])
    for p, g in tables["ifn_scores"].groupby("panel"):
        # Each donor contributes once, with both cell types equally weighted.
        w = g.groupby(["donor", "model"]).mse.mean().unstack()
        if w.shape != (5, 8):
            raise ValueError("incomplete donor panel")
        collect("IFN", p, "MSE", w, ["pooled", "zero", "typed"])
    tables["comparisons"] = pd.concat(rows, ignore_index=True)
    tables["differences"] = pd.concat(gains, ignore_index=True)
    y = np.load(OUT / "arc_observed.npy")
    checks = []
    with np.load(OUT / "arc_frozen.npz") as data:
        observed = (
            a[a.panel == "all"]
            .pivot(index="perturbation", columns="model", values="mse")
            .loc[data["targets"]]
        )
        for m in observed:
            t = alignment_test(y, data[m])
            np.testing.assert_allclose(
                t["observed_mse"], observed[m].mean(), atol=1e-12, rtol=0
            )
            checks.append(dict(model=m, **t))
    tables["alignment"] = pd.DataFrame(checks)
    return tables


def run():
    tables = assemble()
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dest = Path(tmp) / "comparisons.sqlite"
        with closing(sqlite3.connect(dest)) as db:
            for k, t in tables.items():
                t.to_sql(k, db, index=False)
            db.executescript(
                """
            CREATE UNIQUE INDEX paired ON differences(task,panel,metric,model,reference,unit);
            CREATE VIEW failures AS SELECT * FROM differences WHERE gain < -1e-10;
            CREATE VIEW wins AS SELECT * FROM differences WHERE gain > 1e-10;
            """
            )
            if db.execute("pragma integrity_check").fetchone() != ("ok",):
                raise ValueError("integrity check")
        dest.replace(OUT / "comparisons.sqlite")
    for name in ["comparisons", "differences", "alignment"]:
        tables[name].to_csv(OUT / (name + ".tsv"), sep="\t", index=False)
    print(tables["alignment"].round(7).to_string(index=False))


if __name__ == "__main__":
    run()
