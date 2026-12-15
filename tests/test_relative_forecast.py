import numpy as np
import pytest

from cytoweave.relative_forecast import predict, score


def test_isolated_exact_solution():
    b = np.array([1., 3., -2.])
    exact = np.outer(b, 1 - np.exp(-np.array([1., 3., 5., 15.])))
    pred = predict(exact[:, :3], np.zeros((3, 2)))
    for key in ("graph", "unpooled"):
        np.testing.assert_allclose(pred[key], exact)
    np.testing.assert_array_equal(pred["persistence"], exact[:, [0, 1, 2, 2]])
    assert not pred["zero"].any()


def test_pooled_edge_and_isolated_site():
    x = np.arange(9.).reshape(3, 3)
    pred = predict(x, [[1], [1], [0]])
    g, u = pred["graph"], pred["unpooled"]
    np.testing.assert_allclose(g[2], u[2])
    np.testing.assert_allclose(g.sum(0), u.sum(0))
    assert np.all(abs(g[0]-g[1]) < abs(u[0]-u[1]))


def test_membership_is_binary_overlap_not_a_directed_edge_count():
    x = np.arange(9.).reshape(3, 3)
    m = np.array([[1, 0], [1, 1], [0, 1]])
    p = [1, 2, 0]
    a = predict(x, m)
    b = predict(x[p], np.tile(m[p, ::-1], (1, 2)))
    for key in a:
        np.testing.assert_allclose(a[key][p], b[key])


@pytest.mark.parametrize("train,m", [([[1, 3, 5, 15]], [[1]]), ([[1, 2, np.nan]], [[1]]),
                                     ([[1, 2, 3]], [[2]]), ([[1, 2, 3]], [[0], [1]])])
def test_bad_inputs(train, m):
    with pytest.raises(ValueError):
        predict(train, m)


def test_coverage_and_ties():
    s = score([-.5, 1., np.nan, -1.], [0., 0., 0., 0.])
    assert s["coverage"] == .75 and s["spearman"] is None
    assert s["direction"] == pytest.approx(1/3)
    assert s["rmse"] == pytest.approx(np.sqrt(.75))
    assert score([np.nan], [1.])["rmse"] is None
    with pytest.raises(ValueError):
        score([1.], [np.nan])


def test_held_out_values_never_change_forecasts():
    from cytoweave.relative_forecast import train_panel
    x = np.arange(1., 61.).reshape(2, 5, 6)
    m = [[1], [1]]
    train, before = train_panel(x, m)
    x[:, 4, :] = np.nan
    x[:, :, 4:] = 10**10
    after_train, after = train_panel(x, m)
    np.testing.assert_array_equal(train, after_train)
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])


def test_no_baseline_means_no_score():
    from cytoweave.relative_forecast import contrast
    x = np.ones((2, 5, 6))
    x[0, 0] = np.nan
    x[1, 1] = 4
    y = contrast(x, slice(None), slice(1, 5))
    assert np.isnan(y[0]).all()
    np.testing.assert_array_equal(y[1], [2, 0, 0, 0])


def test_viewer_preserves_rows_and_escapes_script(tmp_path, monkeypatch):
    from pathlib import Path
    import json
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/analysis"))
    import egfr_view
    (tmp_path / "test.tsv").write_text("excel_row\tvalue\n42\t</script>\n")
    egfr_view.write_view(tmp_path, "example", ["test"])
    body = (tmp_path / "example.html").read_text()
    payload = body.removeprefix(egfr_view.HEADER).removesuffix(egfr_view.FOOTER)
    assert "</script>" not in payload
    assert json.loads(payload)["test"][1] == ["42", "</script>"]


def test_paired_loss_decomposition_and_missingness():
    from cytoweave.forecast_diagnostics import comparisons, TOL
    b, u = np.zeros(5), np.ones(5)
    y = np.array([.5, .6, .4, np.nan, 1.])
    g = np.array([1., 1., 1., 3., 0.])
    r = comparisons(b, u, g, y)
    np.testing.assert_allclose(r["shape"]+r["sharing"], r["excess"], atol=TOL)
    np.testing.assert_allclose(r["displacement"]-r["alignment"], r["excess"], atol=TOL)
    assert r["excess"][0] == 0 and r["excess"][1] < -TOL and r["excess"][2] > TOL
    assert r["saving"][1] > 0 and r["saving"][2] < 0
    assert all(np.isnan(a[3]) for a in r.values())
    with pytest.raises(ValueError):
        comparisons(b, u[:, None], g, y)
    with pytest.raises(ValueError):
        comparisons(b, u, g, np.full(5, np.inf))


def test_all_splits_and_smoothing():
    from cytoweave.forecast_diagnostics import partitions, diagnose
    splits = list(partitions())
    assert len(splits) == len({tuple(a) for a, _ in splits}) == 15
    assert splits[0] == ([0, 1, 2, 3], [4, 5])
    assert all(len(a) == 4 and sorted(a+b) == list(range(6)) for a, b in splits)
    x = np.arange(1., 61.).reshape(2, 5, 6)
    records = diagnose(x, np.eye(2))
    assert len(records) == 150
    for record in records:
        assert record["smooth"] == pytest.approx(record["baseline"])
        assert record["graph"] == pytest.approx(record["curve"])
    x[0, 0, 0] = 0
    with pytest.raises(ValueError):
        diagnose(x, np.eye(2))


def test_original_split_diagnostics_exclude_heldout_values():
    from cytoweave.forecast_diagnostics import diagnose
    m = np.ones((2, 1))
    x = np.arange(1., 61.).reshape(2, 5, 6)
    def selected():
        return [r for r in diagnose(x, m) if r["split"] == "1234"]
    before = selected()
    x[:, 4, :] *= 7
    x[:, 1:, 4:] *= 13
    after = selected()
    for a, b in zip(before, after, strict=True):
        for k in ("baseline", "curve", "graph", "smooth", "early_mean"):
            assert a[k] == b[k]
        assert a["actual"] != b["actual"]


def test_reference_scale_and_covariance():
    from cytoweave.observation_audit import summarize
    x = np.arange(1., 61.).reshape(2, 5, 6)
    x[0, 1, 0] = np.nan
    a, b = summarize(x), summarize(x * 3.)
    np.testing.assert_allclose(a["contrast"], b["contrast"])
    np.testing.assert_allclose(a["covariance"], b["covariance"])
    np.testing.assert_allclose(a["log_mean"] + np.log2(3), b["log_mean"])
    base = np.var(np.log2(x[0, 0]), ddof=1)/6
    cov = a["covariance"][0]
    np.testing.assert_allclose(cov[~np.eye(4, dtype=bool)], base)
    assert cov[0, 0] == pytest.approx(base+np.nanvar(np.log2(x[0, 1]), ddof=1)/5)


def test_missing_and_single_observation():
    from cytoweave.observation_audit import summarize
    x = np.ones((2, 5, 6))
    x[0, 0] = np.nan
    x[1, 2, 1:] = np.nan
    s = summarize(x)
    assert np.isnan(s["contrast"][0]).all() and np.isnan(s["covariance"][0]).all()
    assert s["contrast"][1, 1] == 0
    assert np.isnan(s["covariance"][1, 1]).all()
    assert np.isnan(s["covariance"][1, :, 1]).all()
    assert s["covariance"][1, 0, 2] == 0
    for v in (0., -1., np.inf, -np.inf):
        x[1, 0, 1] = v
        with pytest.raises(ValueError):
            summarize(x)


def test_reference_choice_changes_target_not_later_measurements():
    from cytoweave.observation_audit import target_pair
    train = np.ones((1, 5, 4))
    val = np.full((1, 5, 2), 4.)
    val[:, 0] = 2
    separate, shared = target_pair(train, val)
    np.testing.assert_array_equal(separate, np.ones((1, 4)))
    np.testing.assert_array_equal(shared, np.full((1, 4), 2.))
    val[:, 0] = np.nan
    separate, shared = target_pair(train, val)
    assert np.isnan(separate).all() and np.isfinite(shared).all()
