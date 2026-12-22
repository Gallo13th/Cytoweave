# tools/verify/boehm_ode.py
"""Boehm/JProteomeRes2014 PEtab 模型的独立 ODE 复核实现。

状态顺序：
    [A, B, AB, AA, BB, nAA, nAB, nBB]

前五个是胞质浓度（Vc=1.4），后三个是核内浓度（Vn=0.45）。
只实现正向模拟与 readout 计算，不包含参数优化。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

# 区室体积
VC: float = 1.4
VN: float = 0.45

# 反应常数与体积比
_Q: float = 1.25e-7
_RHO_VC_OVER_VN: float = VC / VN
_SIGMA_VN_OVER_VC: float = VN / VC

# 单体初始总量对应的常数
_MONOMER_TOTAL: float = 207.6

STATE_NAMES: tuple[str, ...] = (
    "A",
    "B",
    "AB",
    "AA",
    "BB",
    "nAA",
    "nAB",
    "nBB",
)

_SIM_REQUIRED_PARAMS: tuple[str, ...] = (
    "ratio",
    "Epo_degradation_BaF3",
    "k_phos",
    "k_imp_homo",
    "k_imp_hetero",
    "k_exp_homo",
    "k_exp_hetero",
)

_NONNEGATIVE_PARAMS = _SIM_REQUIRED_PARAMS[1:]

_ALLOWED_METHODS: dict[str, str] = {
    "RADAU": "Radau",
    "BDF": "BDF",
}


def _get_float_parameter(p: Mapping[str, Any], name: str) -> float:
    if name not in p:
        raise KeyError(f"missing required parameter: {name!r}")
    raw = p[name]
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"parameter {name!r} must be a real scalar") from exc
    if not math.isfinite(value):
        raise ValueError(f"parameter {name!r} must be finite")
    return value


def _prepare_parameters(p: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(p, Mapping):
        raise TypeError("p must be a mapping of parameter names to nominal values")

    params = {name: _get_float_parameter(p, name) for name in _SIM_REQUIRED_PARAMS}

    ratio = params["ratio"]
    if ratio < 0.0 or ratio > 1.0:
        raise ValueError("ratio must satisfy 0 <= ratio <= 1")

    for name in _NONNEGATIVE_PARAMS:
        if params[name] < 0.0:
            raise ValueError(f"parameter {name!r} must be nonnegative")

    return params


def _normalize_times(times: Any) -> np.ndarray:
    try:
        ts = np.asarray(times, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("times must be a one-dimensional numeric sequence") from exc

    if ts.ndim != 1:
        raise ValueError("times must be one-dimensional")
    if ts.size == 0:
        raise ValueError("times must not be empty")
    if not np.all(np.isfinite(ts)):
        raise ValueError("times must contain only finite values")
    if np.any(ts < 0.0):
        raise ValueError("times must be nonnegative")
    if ts.size > 1 and np.any(np.diff(ts) <= 0.0):
        raise ValueError("times must be strictly increasing")

    return ts.copy()


def _normalize_method(method: Any) -> str:
    if not isinstance(method, str):
        raise ValueError("method must be 'Radau' or 'BDF'")
    key = method.strip().upper()
    try:
        return _ALLOWED_METHODS[key]
    except KeyError as exc:
        raise ValueError("method must be 'Radau' or 'BDF'") from exc


def _initial_state(params: Mapping[str, float]) -> np.ndarray:
    ratio = params["ratio"]
    y0 = np.zeros(8, dtype=np.float64)
    y0[0] = _MONOMER_TOTAL * ratio
    y0[1] = _MONOMER_TOTAL * (1.0 - ratio)
    return y0


def _protein_amounts_from_matrix(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按 A/B 单体当量计算两个守恒量。y 的形状必须为 (N, 8)。"""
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


def _check_solution(out: np.ndarray, params: Mapping[str, float]) -> np.ndarray:
    if out.ndim != 2 or out.shape[1] != 8:
        raise RuntimeError("integrator returned an array with an unexpected shape")
    if not np.all(np.isfinite(out)):
        raise RuntimeError("integrator returned non-finite concentrations")

    y0 = _initial_state(params)
    scale = max(1.0, float(np.max(np.abs(y0))))
    neg_tol = max(1.0e-9, 1.0e-10 * scale)

    min_value = float(np.min(out))
    if min_value < -neg_tol:
        raise RuntimeError(
            f"nonnegativity check failed: minimum concentration is {min_value!r}"
        )

    initial_amounts = y0.reshape(1, 8)
    initial_a, initial_b = _protein_amounts_from_matrix(initial_amounts)
    final_a, final_b = _protein_amounts_from_matrix(out)

    amount_scale = max(
        1.0,
        abs(float(initial_a[0])),
        abs(float(initial_b[0])),
    )
    conservation_tol = max(1.0e-7, 1.0e-8 * amount_scale)

    err_a = float(np.max(np.abs(final_a - initial_a[0])))
    err_b = float(np.max(np.abs(final_b - initial_b[0])))
    if max(err_a, err_b) > conservation_tol:
        raise RuntimeError(
            "protein conservation check failed: "
            f"max |Delta total A|={err_a:.6g}, "
            f"max |Delta total B|={err_b:.6g}, "
            f"tolerance={conservation_tol:.6g}"
        )

    return np.asarray(out, dtype=np.float64)


def simulate(
    p: Mapping[str, Any],
    times: Any,
    method: str = "Radau",
) -> np.ndarray:
    """模拟 Boehm STAT5 模型并返回浓度矩阵，形状为 ``(len(times), 8)``。

    Parameters
    ----------
    p:
        PEtab nominalValue 物理值字典。至少需要：
        ``ratio``, ``Epo_degradation_BaF3``, ``k_phos``,
        ``k_imp_homo``, ``k_imp_hetero``,
        ``k_exp_homo``, ``k_exp_hetero``。
    times:
        一维、有限、非负且严格递增的求值时间序列。积分始终从 t=0 开始。
    method:
        ``"Radau"``（默认）或用于对照的 ``"BDF"``。

    Returns
    -------
    numpy.ndarray
        浓度矩阵，列顺序为
        ``A, B, AB, AA, BB, nAA, nAB, nBB``。
    """
    params = _prepare_parameters(p)
    ts = _normalize_times(times)
    solver_method = _normalize_method(method)

    degradation = params["Epo_degradation_BaF3"]
    k_phos = params["k_phos"]
    k_imp_homo = params["k_imp_homo"]
    k_imp_hetero = params["k_imp_hetero"]
    k_exp_homo = params["k_exp_homo"]
    k_exp_hetero = params["k_exp_hetero"]

    y0 = _initial_state(params)

    if ts.size == 1 and ts[0] == 0.0:
        return _check_solution(y0.reshape(1, 8).copy(), params)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        a, b, ab, aa, bb, naa, nab, nbb = y

        alpha = _Q * math.exp(-degradation * t) * k_phos

        # 胞质二聚化净速率（浓度/时间；Vc 已在体积除项中抵消）
        r_aa = alpha * a * a
        r_ab = alpha * a * b
        r_bb = alpha * b * b

        # 注意：这里直接写各状态的浓度导数。
        da = (
            -2.0 * r_aa
            - r_ab
            + 2.0 * _SIGMA_VN_OVER_VC * k_exp_homo * naa
            + _SIGMA_VN_OVER_VC * k_exp_hetero * nab
        )
        db = (
            -r_ab
            - 2.0 * r_bb
            + _SIGMA_VN_OVER_VC * k_exp_hetero * nab
            + 2.0 * _SIGMA_VN_OVER_VC * k_exp_homo * nbb
        )
        dab = r_ab - k_imp_hetero * ab
        daa = r_aa - k_imp_homo * aa
        dbb = r_bb - k_imp_homo * bb

        dnaa = _RHO_VC_OVER_VN * k_imp_homo * aa - k_exp_homo * naa
        dnab = _RHO_VC_OVER_VN * k_imp_hetero * ab - k_exp_hetero * nab
        dnbb = _RHO_VC_OVER_VN * k_imp_homo * bb - k_exp_homo * nbb

        return np.array(
            [da, db, dab, daa, dbb, dnaa, dnab, dnbb],
            dtype=np.float64,
        )

    def jac(t: float, y: np.ndarray) -> np.ndarray:
        a, b, ab, aa, bb, naa, nab, nbb = y
        alpha = _Q * math.exp(-degradation * t) * k_phos

        j = np.zeros((8, 8), dtype=np.float64)

        # dA
        j[0, 0] = -4.0 * alpha * a - alpha * b
        j[0, 1] = -alpha * a
        j[0, 5] = 2.0 * _SIGMA_VN_OVER_VC * k_exp_homo
        j[0, 6] = _SIGMA_VN_OVER_VC * k_exp_hetero

        # dB
        j[1, 0] = -alpha * b
        j[1, 1] = -alpha * a - 4.0 * alpha * b
        j[1, 6] = _SIGMA_VN_OVER_VC * k_exp_hetero
        j[1, 7] = 2.0 * _SIGMA_VN_OVER_VC * k_exp_homo

        # dAB
        j[2, 0] = alpha * b
        j[2, 1] = alpha * a
        j[2, 2] = -k_imp_hetero

        # dAA
        j[3, 0] = 2.0 * alpha * a
        j[3, 3] = -k_imp_homo

        # dBB
        j[4, 1] = 2.0 * alpha * b
        j[4, 4] = -k_imp_homo

        # dnAA
        j[5, 3] = _RHO_VC_OVER_VN * k_imp_homo
        j[5, 5] = -k_exp_homo

        # dnAB
        j[6, 2] = _RHO_VC_OVER_VN * k_imp_hetero
        j[6, 6] = -k_exp_hetero

        # dnBB
        j[7, 4] = _RHO_VC_OVER_VN * k_imp_homo
        j[7, 7] = -k_exp_homo

        return j

    t_end = float(ts[-1])

    sol = solve_ivp(
        fun=rhs,
        t_span=(0.0, t_end),
        y0=y0,
        method=solver_method,
        t_eval=ts,
        rtol=1.0e-10,
        atol=1.0e-12,
        jac=jac,
    )

    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")

    out = np.asarray(sol.y.T, dtype=np.float64)
    if out.shape != (ts.size, 8):
        raise RuntimeError(
            f"unexpected integrator result shape {out.shape}, "
            f"expected {(ts.size, 8)}"
        )

    return _check_solution(out, params)


def readouts(x: Any, c: Any) -> dict[str, np.ndarray]:
    """计算三个相对 readout。

    参数
    ----
    x:
        浓度数组。支持形状 ``(N, 8)`` 或单状态向量 ``(8,)``。
        使用状态列 ``A, B, AB, AA, BB``，即索引 0..4。
    c:
        PEtab 参数 ``specC17``，必须为有限实数标量。

    返回
    ----
    dict[str, numpy.ndarray]
        ``pSTAT5A_rel``, ``pSTAT5B_rel``, ``rSTAT5A_rel``，均为一维向量。
        若输入为 ``(8,)``，返回长度为 1 的向量。
    """
    try:
        c_array = np.asarray(c, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("c must be a real scalar") from exc

    if c_array.ndim != 0:
        raise ValueError("c must be a scalar")
    cc = float(c_array)
    if not math.isfinite(cc):
        raise ValueError("c must be finite")

    try:
        x_array = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("x must be a numeric array") from exc

    if x_array.ndim == 1:
        if x_array.shape != (8,):
            raise ValueError("one-dimensional x must have shape (8,)")
        x_array = x_array.reshape(1, 8)
    elif x_array.ndim == 2:
        if x_array.shape[1] != 8:
            raise ValueError("two-dimensional x must have shape (N, 8)")
        if x_array.shape[0] == 0:
            raise ValueError("x must contain at least one state row")
    else:
        raise ValueError("x must have shape (8,) or (N, 8)")

    if not np.all(np.isfinite(x_array)):
        raise ValueError("x must contain only finite values")

    a = x_array[:, 0]
    b = x_array[:, 1]
    ab = x_array[:, 2]
    aa = x_array[:, 3]
    bb = x_array[:, 4]

    u = cc * (a + 2.0 * aa) + ab
    v = (1.0 - cc) * (b + 2.0 * bb) + ab
    u_plus_v = u + v

    for name, denominator in (("U", u), ("V", v), ("U+V", u_plus_v)):
        if not np.all(np.isfinite(denominator)):
            raise ValueError(f"{name} denominator contains non-finite values")
        if np.any(denominator == 0.0):
            raise ZeroDivisionError(f"{name} denominator is zero")
        if np.any(denominator < 0.0):
            raise ValueError(f"{name} denominator is negative")

    pstat5a_rel = 100.0 * (ab + 2.0 * cc * aa) / u
    pstat5b_rel = 100.0 * (ab + 2.0 * (1.0 - cc) * bb) / v
    rstat5a_rel = 100.0 * u / u_plus_v

    return {
        "pSTAT5A_rel": np.asarray(pstat5a_rel, dtype=np.float64),
        "pSTAT5B_rel": np.asarray(pstat5b_rel, dtype=np.float64),
        "rSTAT5A_rel": np.asarray(rstat5a_rel, dtype=np.float64),
    }
