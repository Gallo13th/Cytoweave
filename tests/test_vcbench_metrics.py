import numpy as np

from tools.analysis.vcbench_metrics import metrics, pca_lfcspear


def test_perfect_predictions_take_the_extremes():
    rng = np.random.default_rng(7)
    control = rng.poisson(2.0, size=80).astype(float) + 0.1
    truth = control[None, :] * np.exp(rng.normal(0, 0.1, size=(3, 80)))
    out = metrics(truth, truth, control)
    np.testing.assert_allclose(out["pcc"], 1.0)
    np.testing.assert_allclose(out["pdc"], 1.0)
    np.testing.assert_allclose(out["logfc"], 1.0)
    np.testing.assert_allclose(out["rlogfc"], 0.0)
    np.testing.assert_allclose(out["deoverlap"], 1.0)
    np.testing.assert_allclose(out["rmse"], 0.0)


def test_constant_no_change_has_no_delta_signal():
    rng = np.random.default_rng(11)
    control = rng.poisson(2.0, size=80).astype(float) + 0.1
    truth = control[None, :] * np.exp(rng.normal(0, 0.1, size=(3, 80)))
    out = metrics(np.tile(control, (3, 1)), truth, control)
    assert np.isnan(out["pdc"]).all()
    assert np.isfinite(out["pcc"]).all()
    assert np.isfinite(out["rmse"]).all()


def test_pca_lfcspear_runs_on_lfc_matrices():
    rng = np.random.default_rng(17)
    lfc = rng.normal(size=(5, 30))
    out = pca_lfcspear(lfc, lfc, n_components=10)
    np.testing.assert_allclose(out, 1.0)
