# tests/test_boehm_ode.py
from __future__ import annotations

import numpy as np
import pytest

from tools.verify.boehm_ode import VC, VN, readouts, simulate


@pytest.fixture
def params() -> dict[str, float]:
    return {
        "ratio": 0.61,
        "Epo_degradation_BaF3": 0.004,
        "k_phos": 500.0,
        "k_imp_homo": 0.02,
        "k_imp_hetero": 0.03,
        "k_exp_homo": 0.01,
        "k_exp_hetero": 0.012,
        "specC17": 0.37,
    }


def _protein_totals(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = y[:, 0]
    b = y[:, 1]
    ab = y[:, 2]
    aa = y[:, 3]
    bb = y[:, 4]
    naa = y[:, 5]
    nab = y[:, 6]
    nbb = y[:, 7]

    total_a = VC * (a + 2.0 * aa + ab) + VN * (2.0 * naa + nab)
    total_b = VC * (b + 2.0 * bb + ab) + VN * (2.0 * nbb + nab)
    return total_a, total_b


def test_initial_condition_and_shape(params: dict[str, float]) -> None:
    times = np.array([0.0, 0.25, 1.0, 2.5])
    result = simulate(params, times)

    assert isinstance(result, np.ndarray)
    assert result.shape == (len(times), 8)

    ratio = params["ratio"]
    expected0 = np.array(
        [
            207.6 * ratio,
            207.6 * (1.0 - ratio),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )
    assert np.allclose(result[0], expected0, rtol=0.0, atol=1.0e-12)


def test_single_zero_time_is_allowed(params: dict[str, float]) -> None:
    result = simulate(params, [0.0])
    assert result.shape == (1, 8)
    ratio = params["ratio"]
    assert result[0, 0] == pytest.approx(207.6 * ratio, abs=1.0e-12)
    assert result[0, 1] == pytest.approx(207.6 * (1.0 - ratio), abs=1.0e-12)
    assert np.all(result[0, 2:] == 0.0)


def test_times_not_starting_at_zero_return_requested_rows(
    params: dict[str, float],
) -> None:
    result = simulate(params, [0.5, 1.5])
    assert result.shape == (2, 8)
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize(
    "bad_times",
    [
        0.0,
        [],
        [-1.0],
        [0.0, np.nan],
        [0.0, np.inf],
        [0.0, 1.0, 1.0],
        [1.0, 0.0],
        np.zeros((2, 1)),
    ],
)
def test_reject_invalid_times(
    params: dict[str, float],
    bad_times: object,
) -> None:
    with pytest.raises(ValueError):
        simulate(params, bad_times)


def test_reject_unknown_method(params: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        simulate(params, [0.0, 1.0], method="RK45")


def test_radau_and_bdf_agree(params: dict[str, float]) -> None:
    times = np.array([0.0, 0.1, 0.5, 1.0, 2.0])
    radau = simulate(params, times, method="Radau")
    bdf = simulate(params, times, method="BDF")

    assert radau.shape == bdf.shape == (len(times), 8)
    assert np.allclose(radau, bdf, rtol=1.0e-6, atol=1.0e-8)


def test_conservation_and_nonnegativity(params: dict[str, float]) -> None:
    times = np.linspace(0.0, 3.0, 13)
    result = simulate(params, times)

    assert np.all(result >= 0.0)

    total_a, total_b = _protein_totals(result)
    ratio = params["ratio"]
    initial_a = VC * 207.6 * ratio
    initial_b = VC * 207.6 * (1.0 - ratio)

    assert np.allclose(total_a, initial_a, rtol=1.0e-8, atol=1.0e-8)
    assert np.allclose(total_b, initial_b, rtol=1.0e-8, atol=1.0e-8)


def test_zero_phosphorylation_is_stationary(params: dict[str, float]) -> None:
    p0 = dict(params)
    p0["k_phos"] = 0.0

    times = np.array([0.0, 0.5, 2.0, 5.0])
    result = simulate(p0, times)

    ratio = params["ratio"]
    expected_a = 207.6 * ratio
    expected_b = 207.6 * (1.0 - ratio)

    assert np.allclose(result[:, 0], expected_a, rtol=0.0, atol=1.0e-10)
    assert np.allclose(result[:, 1], expected_b, rtol=0.0, atol=1.0e-10)
    assert np.allclose(result[:, 2:], 0.0, rtol=0.0, atol=1.0e-10)


@pytest.mark.parametrize("ratio", [0.0, 1.0])
def test_ratio_endpoints_preserve_absent_monomer(
    params: dict[str, float],
    ratio: float,
) -> None:
    p = dict(params)
    p["ratio"] = ratio

    times = np.array([0.0, 0.2, 1.0, 2.0])
    result = simulate(p, times)

    if ratio == 1.0:
        # 没有 B，因此 B、同型 BB、异型 AB 以及相关核状态必须始终为零。
        absent_columns = [1, 2, 4, 6, 7]
    else:
        # 没有 A，因此 A、AA、异型 AB 以及相关核状态必须始终为零。
        absent_columns = [0, 2, 3, 5, 6]

    assert np.max(np.abs(result[:, absent_columns])) < 1.0e-12


def test_readouts_manual_formula() -> None:
    x = np.array(
        [[10.0, 20.0, 4.0, 3.0, 5.0, 1.0, 2.0, 3.0]],
        dtype=np.float64,
    )
    c = 0.2

    got = readouts(x, c)

    u = 0.2 * (10.0 + 2.0 * 3.0) + 4.0  # 7.2
    v = 0.8 * (20.0 + 2.0 * 5.0) + 4.0  # 28.0

    expected_a = 100.0 * (4.0 + 2.0 * 0.2 * 3.0) / u
    expected_b = 100.0 * (4.0 + 2.0 * 0.8 * 5.0) / v
    expected_r = 100.0 * u / (u + v)

    assert set(got) == {"pSTAT5A_rel", "pSTAT5B_rel", "rSTAT5A_rel"}
    for value in got.values():
        assert isinstance(value, np.ndarray)
        assert value.shape == (1,)

    assert got["pSTAT5A_rel"][0] == pytest.approx(expected_a)
    assert got["pSTAT5B_rel"][0] == pytest.approx(expected_b)
    assert got["rSTAT5A_rel"][0] == pytest.approx(expected_r)


def test_readouts_accept_single_state_vector_and_full_matrix(
    params: dict[str, float],
) -> None:
    times = np.array([0.0, 0.5, 1.0])
    states = simulate(params, times)

    whole = readouts(states, params["specC17"])
    for key in ("pSTAT5A_rel", "pSTAT5B_rel", "rSTAT5A_rel"):
        assert whole[key].shape == (len(times),)

    one = readouts(states[0], params["specC17"])
    for key in ("pSTAT5A_rel", "pSTAT5B_rel", "rSTAT5A_rel"):
        assert one[key].shape == (1,)
        assert one[key][0] == pytest.approx(whole[key][0])

    # t=0 无二聚体，两个磷酸化相对量应为 0。
    assert whole["pSTAT5A_rel"][0] == pytest.approx(0.0, abs=1.0e-12)
    assert whole["pSTAT5B_rel"][0] == pytest.approx(0.0, abs=1.0e-12)


def test_readouts_reject_zero_denominators() -> None:
    all_zero = np.zeros((1, 8), dtype=np.float64)
    with pytest.raises(ZeroDivisionError):
        readouts(all_zero, 0.5)

    only_ab_zero_and_a_positive = np.zeros((1, 8), dtype=np.float64)
    only_ab_zero_and_a_positive[0, 0] = 10.0
    only_ab_zero_and_a_positive[0, 1] = 10.0

    # c=0 时 U=AB；此处 AB=AA=0，因此 U=0。
    with pytest.raises(ZeroDivisionError):
        readouts(only_ab_zero_and_a_positive, 0.0)

    # c=1 时 V=AB；此处 AB=BB=0，因此 V=0。
    with pytest.raises(ZeroDivisionError):
        readouts(only_ab_zero_and_a_positive, 1.0)


def test_readouts_reject_invalid_shapes() -> None:
    with pytest.raises(ValueError):
        readouts(np.zeros((2, 7), dtype=np.float64), 0.5)

    with pytest.raises(ValueError):
        readouts(np.zeros((8,), dtype=np.float64), np.array([0.5]))
