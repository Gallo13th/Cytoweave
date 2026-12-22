import pandas as pd
import pytest
from tools.analysis.paper_support import (
    parse_panel,
    parse_summary,
    matched_transfer,
    compare,
    metric_counts,
    fallback_panel,
)


def _xlsx(tmp_path, name, df):
    p = tmp_path / (name + ".xlsx")
    with pd.ExcelWriter(p) as w:
        df.to_excel(w, sheet_name=name, index=False)
    return p


def _panel(tmp_path, rows):
    df = pd.DataFrame(
        rows, columns=["dataset_name", "seed", "train", "perturbation", "method", "l2"]
    )
    return parse_panel(_xlsx(tmp_path, "Panel A", df))


def test_panel_ok(tmp_path):
    out = _panel(
        tmp_path, [["d", 1, "test", "p", "m1", 0.1], ["d", 1, "test", "p", "m2", 0.2]]
    )
    assert list(out.columns) == [
        "dataset_name",
        "seed",
        "train",
        "perturbation",
        "method",
        "l2",
    ]
    assert len(out) == 2


def test_panel_bad(tmp_path):
    with pytest.raises(ValueError):
        _panel(
            tmp_path,
            [["d", 1, "test", "p", "m1", 0.1], ["d", 1, "test", "p", "m1", 0.2]],
        )
    with pytest.raises(ValueError):
        _panel(
            tmp_path,
            [["d", 1, "test", "p", "m1", 0.1], ["d", 1, "val", "p", "m2", 0.2]],
        )
    with pytest.raises(ValueError):
        _panel(tmp_path, [["d", 1, "test", "p", "m1", -1]])
    with pytest.raises(ValueError):
        _panel(tmp_path, [["d", 1, "bad", "p", "m1", 0.1]])


METRICS = [f"m{i}" for i in range(18)]


def _summary(tmp_path, rows):
    data = [
        ["title"] + [None] * 20,
        [None] * 21,
        ["Dataset", "Type", "Model"] + METRICS,
    ] + rows
    p = tmp_path / "Results.xlsx"
    pd.DataFrame(data).to_excel(p, sheet_name="Results", index=False, header=False)
    return parse_summary(p)


def test_summary_ok(tmp_path):
    r1 = ["d", "Test", "modelA", "0.123 ± 0.002"] + ["-"] * 17
    r2 = [None, None, "modelB"] + ["-"] * 18
    out = _summary(tmp_path, [r1, r2])
    a = out[(out.method == "modelA") & (out.metric == "m0")].iloc[0]
    b = out[(out.method == "modelB") & (out.metric == "m0")].iloc[0]
    assert len(out) == 36
    assert a["mean"] == 0.123 and a["sem"] == 0.002
    assert b[["mean", "sem"]].isna().all()


def test_summary_bad(tmp_path):
    r = ["d", "Test", "modelA", "0.123 ± 0.002"] + ["-"] * 17
    with pytest.raises(ValueError):
        _summary(tmp_path, [["d", "Test", "modelA", "bad"] + ["-"] * 17])
    with pytest.raises(ValueError):
        _summary(tmp_path, [r, r])


def test_matched_transfer():
    a = pd.DataFrame(
        [
            dict(
                dataset_name="adamson",
                seed=1,
                train="test",
                perturbation="x",
                method="mean",
                l2=10.0,
            ),
            dict(
                dataset_name="adamson",
                seed=1,
                train="test",
                perturbation="x",
                method="gears",
                l2=8.0,
            ),
            dict(
                dataset_name="adamson",
                seed=1,
                train="test",
                perturbation="y",
                method="mean",
                l2=20.0,
            ),
            dict(
                dataset_name="adamson",
                seed=1,
                train="test",
                perturbation="y",
                method="gears",
                l2=18.0,
            ),
        ]
    )
    c = pd.concat(
        [
            a,
            pd.DataFrame(
                [
                    dict(
                        dataset_name="adamson",
                        seed=1,
                        train="test",
                        perturbation="x",
                        method="lpm_k562PertEmb",
                        l2=9.0,
                    ),
                    dict(
                        dataset_name="adamson",
                        seed=1,
                        train="test",
                        perturbation="y",
                        method="lpm_k562PertEmb",
                        l2=19.0,
                    ),
                    dict(
                        dataset_name="adamson",
                        seed=1,
                        train="test",
                        perturbation="x",
                        method="lpm_rpe1PertEmb",
                        l2=7.0,
                    ),
                    dict(
                        dataset_name="adamson",
                        seed=1,
                        train="test",
                        perturbation="y",
                        method="lpm_rpe1PertEmb",
                        l2=17.0,
                    ),
                ]
            ),
        ],
        ignore_index=True,
    )
    m = matched_transfer(a, c)
    assert set(m["method"]) == {"mean", "gears", "lpm_k562PertEmb"}
    assert len(m) == 6
    full = pd.concat([a, a[a.perturbation == "x"].assign(perturbation="z")])
    result = fallback_panel(full, m)
    assert result.iloc[1].gain == pytest.approx(2 / 40)
    assert result.iloc[1].coverage == pytest.approx(2 / 3)
    bad = a.copy()
    bad.loc[(bad.method == "mean") & (bad.perturbation == "x"), "l2"] = 999.0
    with pytest.raises(ValueError):
        matched_transfer(bad, c)


def test_compare_numeric():
    vals = {
        ("x", "mean"): (10, 10),
        ("x", "gears"): (8, 8),
        ("x", "lpm_k562PertEmb"): (7, 7),
        ("y", "mean"): (20, 20),
        ("y", "gears"): (18, 18),
        ("y", "lpm_k562PertEmb"): (19, 19),
    }
    rows = [
        dict(
            dataset_name="adamson",
            seed=s,
            train="test",
            perturbation=p,
            method=m,
            l2=float(v if s == 1 else v2),
        )
        for (p, m), (v, v2) in vals.items()
        for s in (1, 2)
    ]
    result, _ = compare(pd.DataFrame(rows))
    sub = result[(result.subset == "test") & (result.loss == "L2")]
    g = sub[sub.method == "gears"].iloc[0]
    assert g.gain == pytest.approx(4 / 30)
    assert g.by_record == pytest.approx(5 / 30)
    lpm = sub[sub.method == "lpm_k562PertEmb"].iloc[0]
    assert lpm.gain == pytest.approx(4 / 30)


def test_metric_counts_direction_missing():
    s = pd.DataFrame(
        [
            dict(dataset="d1", method="Dataset Mean", metric="acc↑", mean=0.5),
            dict(dataset="d1", method="Dataset Mean", metric="loss↓", mean=10.0),
            dict(dataset="d1", method="Dataset Mean", metric="f1↑", mean=0.8),
            dict(dataset="d1", method="Dataset Mean", metric="auc↓", mean=0.2),
            dict(dataset="d1", method="p", metric="acc↑", mean=0.6),
            dict(dataset="d1", method="p", metric="loss↓", mean=11.0),
            dict(dataset="d1", method="p", metric="f1↑", mean=0.8),
        ]
    )
    out = metric_counts(s)
    r = out[(out.dataset == "d1") & (out.method == "p")].iloc[0]
    assert (r.better, r.tied, r.worse, r.missing) == (1, 1, 1, 1)
