import numpy as np
import pytest

from tools.analysis.vcc_reports import check_row, normalize, KEYS
from tools.analysis.h1_update import components, fit


def test_hard_domain_vs_conditional_ceiling():
    r = dict(pds=.872, des=.3488, mae=1.02)
    assert check_row(r.copy(), "25_final")["status"] == "compatible"
    assert check_row(dict(r, des=1.01), "25_final")["status"] == "untrusted"
    assert check_row(dict(r, pds=.87201), "25_final")["flags"] == "pds_lattice"
    assert check_row(dict(r, rho_count=None), "25_generalist")["status"] == "incomplete"


def test_scaled_is_not_raw():
    r = dict(pds=.5, mse=-.1, nmae=20, fid=1, reach=.1, jac=.1)
    r.update({"score_"+k: 0. for k in KEYS})
    r.update(score_fid=1.2, overall=.2)
    assert check_row(r.copy(), "26_test")["status"] == "compatible"
    for change in [dict(overall=.21), dict(score_mse=1.1, overall=2.3/6),
                   dict(score_nmae=-7, overall=-5.8/6), dict(fid=1.2)]:
        assert check_row(dict(r, **change), "26_test")["status"] == "untrusted"


def test_percentile_ties_direction_and_exclusions():
    rows = [dict(rank=i, mae=v, pds=.505, status=s) for i, (v, s) in enumerate(
        [(0, "untrusted"), (1, "compatible"), (2, "compatible"), (2, "incomplete")])]
    df = normalize("25_final", rows)
    np.testing.assert_allclose(df.pct_mae, [np.nan, 1, .25, .25])
    np.testing.assert_allclose(df.pds_skill, 0)


def test_loo_and_weights():
    src = dict(a=np.array([1.]), b=np.array([3.]), c=np.array([7.]))
    terms = dict(a={"x"}, b={"x"}, c={"z"})
    base, direction = components(["a", "q"], src, terms)
    np.testing.assert_allclose(base[:, 0], [5., 11/3])
    np.testing.assert_allclose(direction[:, 0], [-2., 0])
    for a in [-1., .25, 2.]:
        assert fit(base, direction, base + a*direction) == pytest.approx(np.clip(a, 0, 1))
    with pytest.raises(ValueError):
        fit(base, direction*0, base)


def test_held_out_responses_do_not_fit_context_weight(tmp_path):
    import pandas as pd
    from tools.analysis.k562_update import leave_context_out

    ctx = pd.DataFrame({"context": list("abcd") * 2, "op": ["x"]*4 + ["y"]*4})
    meta = {"genes": ["x", "y", "z"]}
    np.save(tmp_path / "tested.npy", np.ones((8, 3), bool))
    effects = np.arange(24, dtype=float).reshape(8, 3)

    def result():
        np.save(tmp_path / "delta_p.npy", effects)
        return leave_context_out(tmp_path, ctx, meta).set_index("context").loc["a"]

    before = result()
    effects[[0, 4]] += 1000
    after = result()
    assert before.beta == after.beta
    assert before.calibrated != after.calibrated
    assert before.genes == 1
