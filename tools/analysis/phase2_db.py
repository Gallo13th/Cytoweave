"""Build an offline database from the frozen study, challenge and paper score tables."""

from contextlib import closing
from pathlib import Path
import os
import sqlite3
import tempfile

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "local-data/phase2"
KEYS = ["study", "donor", "cell", "time", "panel"]
METRICS = ["mse", "mae", "band_accuracy", "sign_accuracy", "spearman", "w1"]
LOW = {"mse", "mae", "w1"}


def compare(df):
    keys = KEYS + ["model"]
    if df.empty or df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError("duplicate or incomplete evaluation unit")
    if not df.groupby(KEYS).model.apply(lambda g: {"pooled", "zero"}.issubset(g)).all():
        raise ValueError("missing baseline")
    s = df.melt(keys, METRICS, "metric", "value")
    if np.isinf(s.value.to_numpy(float)).any():
        raise ValueError("infinite metric")
    base = s[s.model.isin(["pooled", "zero"])].rename(
        columns={"model": "baseline", "value": "base_value"}
    )
    c = s.merge(base, on=KEYS + ["metric"])
    c = c[c.model != c.baseline].copy()
    c["gain"] = (c.value - c.base_value) * np.where(c.metric.isin(LOW), -1, 1)
    c["outcome"] = np.select(
        [c.gain.isna(), c.gain < 0, c.gain > 0], ["undefined", "loss", "win"], "tie"
    )
    return s, c


def build(df, path, extras=None):
    scores, comps = compare(df)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    os.close(fd)
    try:
        with closing(sqlite3.connect(tmp)) as db:
            for name, table in dict(
                scores=scores, comparisons=comps, units=df, **(extras or {})
            ).items():
                table.to_sql(name, db, index=False)
            db.executescript(
                """
                CREATE UNIQUE INDEX score_key ON scores(study,donor,cell,time,panel,model,metric);
                CREATE UNIQUE INDEX cmp_key ON comparisons(study,donor,cell,time,panel,model,baseline,metric);
                CREATE VIEW failures AS SELECT * FROM comparisons WHERE gain<0;
                CREATE VIEW advantage AS SELECT study, cell, time, panel, model,baseline,metric,
                    count(gain) AS evaluated, avg(gain) AS mean_gain,
                    sum(outcome='win') AS wins, sum(outcome='loss') AS losses,
                    sum(outcome='undefined') AS undefined
                    FROM comparisons GROUP BY study,cell,time,panel,model,baseline,metric;
            """
            )
            if extras and "arc" in extras:
                db.executescript(
                    """
                    CREATE VIEW panel_failures AS
                    SELECT a.*,b.model AS baseline,b.mse AS baseline_mse FROM arc_panel a
                    JOIN arc_panel b USING(panel,perturbation)
                    WHERE b.model IN ('zero','pooled') AND a.mse>b.mse;
                    CREATE VIEW arc_failures AS
                    SELECT a.*,b.value AS control_value FROM arc a JOIN arc b
                    USING(protocol,scope,perturbation,metric)
                    WHERE a.model!='control' AND b.model='control' AND
                    CASE WHEN a.metric IN ('mae','de_wilcoxon_lfc_nmae')
                        THEN a.value>b.value ELSE a.value<b.value END;
                    CREATE VIEW paper_failures AS SELECT * FROM paper_comparison WHERE gain<0;
                """
                )
            if db.execute("pragma integrity_check").fetchone() != ("ok",):
                raise ValueError("invalid database")
            db.commit()
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def arc_tables():
    out = []
    agg = []
    for scope, protocol, pat in [
        ("sample", "2025", "2025_"),
        ("full", "2025", "2025_full_"),
        ("H1-replay", "2026", "2026_"),
    ]:
        for model in ["control", "mean", "annotation"]:
            path = OUT / "arc" / (pat + model)
            a = pd.read_table(path / "detail.tsv")
            b = pd.read_table(path / "summary.tsv")
            if protocol == "2025":
                a = a.melt("perturbation", var_name="metric")
                b = (
                    b[b.statistic == "mean"]
                    .drop(columns="statistic")
                    .melt(var_name="metric")
                )
            else:
                members = [
                    "de_wilcoxon_direction_fidelity_yield_raw",
                    "de_wilcoxon_direction_reach_raw",
                    "de_wilcoxon_lfc_nmae",
                    "de_wilcoxon_sig_jaccard",
                    "pds_cosine",
                    "expr_mse_unbiased_capped_norm",
                ]
                a = a[a.metric.isin(members)]
                b = b[b.metric.isin(members)].rename(columns={"mean": "value"})
            if a.perturbation.nunique() != 50 or len(b) != (
                3 if protocol == "2025" else 6
            ):
                raise ValueError(path)
            if protocol == "2026":
                # Normalized expression error is defined only as a ratio of sums.
                index = pd.MultiIndex.from_product(
                    [sorted(a.perturbation.unique()), members[:-1]],
                    names=["perturbation", "metric"],
                )
                a = a.set_index(["perturbation", "metric"]).reindex(index).reset_index()
            if (
                a.duplicated(["perturbation", "metric"]).any()
                or not np.isfinite(b.value).all()
            ):
                raise ValueError("invalid metric records")
            out.append(a.assign(model=model, scope=scope, protocol=protocol))
            agg.append(b.assign(model=model, scope=scope, protocol=protocol))
    return pd.concat(out), pd.concat(agg)


def diagnose(frame, models):
    """Post-hoc squared-error decomposition. Never return corrected forecasts."""
    keys = ["donor", "cell", "time"]
    required = keys + ["gene", "reactome", "jak", "actual", "pooled", "zero"]
    if (
        frame.empty
        or not frame.columns.is_unique
        or not set(required + models) <= set(frame)
        or frame[required + models].isna().any().any()
        or frame.duplicated(keys + ["gene"]).any()
    ):
        raise ValueError("invalid case keys or values")
    if not all(pd.api.types.is_bool_dtype(frame[c]) for c in ("reactome", "jak")):
        raise ValueError("panel flags must be boolean")
    if (
        not np.isfinite(
            frame[["actual", "pooled", "zero"] + models].to_numpy(float)
        ).all()
        or (frame.zero != 0).any()
    ):
        raise ValueError("invalid observation or baseline")
    out = []
    for panel in ("all", "reactome", "jak"):
        d = frame if panel == "all" else frame.loc[frame[panel]]
        if d.empty:
            continue
        y = d.actual
        for model in models:
            p = d[model]
            # Form products per gene before averaging over each observational unit.
            g = (
                d[keys]
                .assign(b=p * p, c=p * y, gain=(y - d.pooled) ** 2 - (y - p) ** 2)
                .groupby(keys)
                .mean()
            )
            b, c, gain = g.mean()
            donors = g.index.get_level_values("donor")
            loo = [g.gain[donors != donor].mean() for donor in donors.unique()]
            out.append(
                dict(
                    panel=panel,
                    model=model,
                    B=b,
                    C=c,
                    gain_zero=2 * c - b,
                    gain_pooled=gain,
                    oracle_scale=c / b if b else np.nan,
                    oracle_gain=c * c / b if b else 0.0,
                    gain_pooled_min=min(loo),
                    gain_pooled_max=max(loo),
                )
            )
    return pd.DataFrame(out)


def diagnostics():
    cross = pd.read_table(OUT / "cross_cases.tsv.gz").assign(time=21)
    membership = cross[["gene", "reactome", "jak"]].drop_duplicates()
    time = (
        pd.read_table(OUT / "time_cases.tsv.gz")
        .assign(cell="PBMC_mixture")
        .merge(membership, on="gene", how="left", validate="many_to_one")
    )
    return pd.concat(
        [
            diagnose(cross, ["zero", "pooled", "typed", "shrink", "ode"]).assign(
                study="GSE306664"
            ),
            diagnose(
                time, ["zero", "pooled", "individual", "shrink", "last", "ode"]
            ).assign(study="GSE226572"),
        ]
    )


def audit_arc_split():
    a, b = [
        pd.read_table(OUT / "arc" / (k + "_cells.tsv.gz"), index_col=0)
        for k in ["Training", "Validation"]
    ]
    shared = a.index.intersection(b.index)
    if len(shared) != 38176 or any(
        not d.index.is_unique
        or set(d.index[d.target_gene == "non-targeting"]) != set(shared)
        for d in (a, b)
    ):
        raise ValueError("unexpected training/validation overlap")
    return pd.DataFrame(
        {
            "split": ["Training", "Validation"],
            "n": [len(a), len(b)],
            "shared_control": len(shared),
            "operations": [a.target_gene.nunique() - 1, b.target_gene.nunique() - 1],
        }
    )


def run():
    df = pd.concat(
        [pd.read_table(OUT / (n + "_scores.tsv.gz")) for n in ["time", "cross"]],
        ignore_index=True,
    )
    tables = {
        "paper_" + k: pd.read_table(OUT.parent / "paper-support" / (k + ".tsv"))
        for k in [
            "comparison",
            "transfer",
            "reported",
            "records",
            "fallback",
            "metric_counts",
        ]
    }
    for k in ["cross_cases", "cross_w1", "cross_units", "time_units", "time_cases"]:
        tables[k] = pd.read_table(OUT / (k + ".tsv.gz"))
    tables["norman_reproduction"] = pd.read_table(OUT / "norman_reproduction.tsv")
    tables["diagnostics"] = diagnostics()
    tables["arc_panel"] = pd.read_table(OUT / "arc_panel.tsv")
    tables["arc_split"] = audit_arc_split()
    tables["sources"] = pd.read_table(OUT.parents[1] / "docs/math/phase2-sources.tsv")
    tables["arc"], tables["arc_summary"] = arc_tables()
    for name in ["normalized_2025", "h1_splits", "h1_anchors"]:
        tables[name] = pd.read_table(OUT / "arc" / (name + ".tsv"))
    tables["local_2026"] = pd.concat(
        [
            pd.read_table(OUT / "arc" / ("2026_" + m) / "local_scores.tsv").assign(
                model=m
            )
            for m in ("control", "mean", "annotation")
        ]
    )
    if tables["local_2026"].real_bundle_digest.nunique() != 1:
        raise ValueError("inconsistent local reference")
    tables["cross_source"] = pd.read_table(OUT / "cross_source.tsv.gz")
    tables["cross_libraries"] = pd.read_table(OUT.parent / "study-screen/matrices.tsv")
    build(df, OUT / "audit.sqlite", tables)
    with closing(sqlite3.connect(OUT / "audit.sqlite")) as db:
        for name in [
            "diagnostics",
            "failures",
            "advantage",
            "arc_summary",
            "arc_failures",
        ]:
            result = pd.read_sql_query("SELECT * FROM " + name, db)
            result.to_csv(OUT / (name + ".tsv"), sep="\t", index=False)
            print(name, len(result))
    summary = df.groupby(["study", "panel", "model"])[METRICS].mean().reset_index()
    summary["rmse"] = np.sqrt(summary.mse)
    summary.to_csv(OUT / "summary.tsv", index=False, sep="\t")


if __name__ == "__main__":
    run()
