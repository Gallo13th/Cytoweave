"""Two retrospective physical and statistical checks on published data.

Temperature observations transcribed from Rahmawati & Bundjali (2012), Table 1.
https://jurnal.ugm.ac.id/ijc/article/viewFile/21345/14050
The R Puromycin dataset describes two runs only. No independent-study claim.
"""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from cytoweave.parameter_transfer import SharedGaussian, factor

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "local-data/parameter-transfer"
URL = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/Puromycin.csv"
SHA = "389be46927d2217b13d48b5b9ec56374007a87ea607c8e6f004c17683c427c70"


def _arrays(*args):
    arrays = tuple(np.asarray(a, float) for a in args)
    if any(
        a.ndim != 1
        or a.shape != arrays[0].shape
        or not len(a)
        or not np.isfinite(a).all()
        for a in arrays
    ):
        raise ValueError("incompatible observations")
    return arrays


def predict(x, y, g, query, labels, mode):
    """Saturating curves with either, both, or neither parameter shared."""
    x, y = _arrays(x, y)
    (query,) = _arrays(query)
    g, labels = np.asarray(g), np.asarray(labels)
    if (
        g.shape != x.shape
        or query.shape != labels.shape
        or min(x) <= 0
        or min(query) < 0
    ):
        raise ValueError("invalid curve coordinates")
    if mode not in ("pool", "shape", "scale", "local"):
        raise ValueError("invalid sharing")
    groups = np.unique(g)
    if not np.isin(labels, groups).all():
        raise ValueError("unknown group")
    xs, ys = [], []
    for u in groups:
        m = g == u
        ux, inv = np.unique(x[m], return_inverse=True)
        if len(ux) < 2:
            raise ValueError("need two distinct positive inputs per group")
        xs.append(ux)
        ys.append(np.bincount(inv, weights=y[m]) / np.bincount(inv))
    nu = len(groups) if mode in ("shape", "local") else 1
    nk = len(groups) if mode in ("scale", "local") else 1

    def evaluate(theta, i, q):
        V = np.exp(theta[i if nu > 1 else 0])
        K = np.exp(theta[nu + (i if nk > 1 else 0)])
        return V * q / (K + q)

    def residual(theta):
        return np.concatenate(
            [
                (evaluate(theta, i, a) - ys[i]) / np.sqrt(len(a))
                for i, a in enumerate(xs)
            ]
        )

    start = np.log([max(max(y), 1e-3)] * nu + [np.median(x)] * nk)
    res = least_squares(residual, start, max_nfev=10000)
    if not res.success:
        raise RuntimeError(res.message)
    return evaluate(res.x, np.searchsorted(groups, labels), query)


def curves(fetch):
    path = OUT / "puromycin.csv"
    raw = (
        urlopen(URL, timeout=30).read()
        if fetch and not path.exists()
        else path.read_bytes()
    )
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("unexpected data revision")
    if not path.exists():
        path.write_bytes(raw)
    df = pd.read_csv(path)
    rows = []
    for x, q in df.groupby("conc"):
        train = df[df.conc != x]
        for mode in ["pool", "shape", "scale", "local"]:
            p = predict(train.conc, train.rate, train.state, q.conc, q.state, mode)
            rows.append(q.assign(mode_name=mode, prediction=p))
        rows.append(
            q.assign(
                mode_name="mean",
                prediction=q.state.map(train.groupby("state").rate.mean()),
            )
        )
    cases = pd.concat(rows)
    cases["squared"] = (cases.prediction - cases.rate) ** 2
    cases.to_csv(OUT / "curve_cases.tsv", sep="\t", index=False)
    scores = cases.groupby(["mode_name", "state", "conc"]).squared.mean()
    return np.sqrt(scores.groupby(level=0).mean()).rename("rmse")


def rates(temp, time, fraction):
    temp, time, fraction = _arrays(temp, time, fraction)
    if min(temp) <= 0 or min(time) < 0 or min(fraction) <= 0 or max(fraction) > 1:
        raise ValueError("physical domain")
    out = []
    for T in np.unique(temp):
        m = (temp == T) & (time > 0)
        t = time[m]
        if not len(t):
            raise ValueError("no post-initial data")
        k = -(t @ np.log(fraction[m])) / (t @ t)
        if k <= 0:
            raise ValueError("nonpositive log-rate argument")
        out.append(k)
    return np.unique(temp), np.array(out)


def design(T):
    return np.column_stack((np.ones(len(T)), 1000 * (1 / 333.15 - 1 / T)))


def leave_temperature(temp, time, fraction, hold):
    temp, time, fraction = _arrays(temp, time, fraction)
    mask = temp == hold
    if not mask.any() or hold <= 0 or min(time) < 0:
        raise ValueError("invalid holdout")
    T, k = rates(temp[~mask], time[~mask], fraction[~mask])
    A = design(T)
    coef, _, rank, _ = np.linalg.lstsq(A, np.log(k), rcond=None)
    if rank != 2:
        raise ValueError("two different training temperatures required")
    return np.exp(-np.exp(design(temp[mask]) @ coef) * time[mask]), coef


def thermal():
    w = pd.read_csv(ROOT / "docs/math/ascorbate.csv")
    d = w.melt(["celsius", "initial_molar"], var_name="minutes", value_name="remaining")
    T = d.celsius.to_numpy() + 273.15
    t = d.minutes.to_numpy(float)
    f = d.remaining.to_numpy() / 100
    rows = []
    for hold in np.unique(T):
        pred, _ = leave_temperature(T, t, f, hold)
        test = T == hold
        train_T, k = rates(T[~test], t[~test], f[~test])
        nearest = np.isclose(abs(train_T - hold), min(abs(train_T - hold)))
        curves = d.loc[test].assign(
            minutes=t[test],
            arrhenius=100 * pred,
            constant=100 * np.exp(-k.mean() * t[test]),
            nearest=100 * np.exp(-k[nearest].mean() * t[test]),
        )
        rows.append(curves)
    cases = pd.concat(rows)
    cases.to_csv(OUT / "thermal_cases.tsv", sep="\t", index=False)
    u = cases[cases.minutes > 0]
    loss = u[["constant", "nearest", "arrhenius"]].sub(u.remaining, axis=0) ** 2
    score = np.sqrt(loss.groupby(u.celsius).mean())
    score.loc["all"] = np.sqrt(loss.mean())
    # Illustrative noise and prior scales only. Never used for the held-out scores.
    temp, k = rates(T, t, f)
    A = design(temp)
    z = np.log(k)
    m = np.array([-7.0, 0.0])
    C = np.diag([4.0, 25.0])
    state = SharedGaussian(m, C)
    trace = []
    for i, kelvin in enumerate(temp):
        state.put(str(kelvin), *factor(A[i : i + 1], z[i : i + 1], [[0.04]]))
        precision = np.linalg.inv(C) + A[: i + 1].T @ A[: i + 1] / 0.04
        rhs = np.linalg.solve(C, m) + A[: i + 1].T @ z[: i + 1] / 0.04
        np.testing.assert_allclose(
            state.mean, np.linalg.solve(precision, rhs), atol=1e-10
        )
        trace.append(
            dict(
                added_C=round(kelvin - 273.15),
                rank=state.rank,
                log_rate=state.mean[0],
                slope=state.mean[1],
                slope_sd=np.sqrt(state.variance([0, 1])),
                slope_estimable=state.estimable([0, 1]),
            )
        )
    pd.DataFrame(trace).to_csv(OUT / "updates.tsv", sep="\t", index=False)
    return score


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    OUT.mkdir(exist_ok=True, parents=True)
    for key, s in [("curve", curves(ap.parse_args().fetch)), ("thermal", thermal())]:
        s.to_csv(OUT / (key + "_summary.tsv"), sep="\t")
        print(s)
