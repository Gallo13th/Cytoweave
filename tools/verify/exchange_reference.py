"""Compare the analytical amount trajectory with numerical integration."""

import math
from numbers import Real
from scipy.integrate import solve_ivp


def _n(x, name):
    if not isinstance(x, Real) or isinstance(x, bool):
        raise ValueError(name)
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(name)
    if not math.isfinite(v) or (name != "value" and v < 0):
        raise ValueError(name)
    return v


def verify(initial, rows):
    if not isinstance(initial, (tuple, list)) or len(initial) != 3:
        raise ValueError("initial")
    A0, B0, k = (_n(x, n) for x, n in zip(initial, ("A0", "B0", "k")))
    rows = list(rows)
    if not rows:
        raise ValueError("rows")
    ts, obs = [], []
    for r in rows:
        if not isinstance(r, (tuple, list)) or len(r) != 2:
            raise ValueError("row")
        ts.append(_n(r[0], "time"))
        obs.append(_n(r[1], "value"))
    tmax = max(ts)
    if tmax == 0:
        An, Bn = [A0] * len(ts), [B0] * len(ts)
    else:
        sol = solve_ivp(
            lambda t, y: [-k * y[0], k * y[0]],
            (0.0, tmax),
            (A0, B0),
            dense_output=True,
            rtol=1e-10,
            atol=1e-12,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        st = [sol.sol(t) for t in ts]
        An = [float(s[0]) for s in st]
        Bn = [float(s[1]) for s in st]
    Be = [B0 - A0 * math.expm1(-k * t) for t in ts]
    max_error = max(abs(b - e) for b, e in zip(Bn, Be))
    max_mass_error = max(abs(a + b - (A0 + B0)) for a, b in zip(An, Bn))
    if not all(math.isfinite(v) for v in (*An, *Bn, *Be, max_mass_error, max_error)):
        raise ValueError("not finite")
    if max_mass_error > 1e-10 or max_error > 1e-9 or min(An + Bn) < -1e-10:
        raise ValueError("trajectory mismatch")
    sig = 0.1
    nll = len(obs) * 0.5 * math.log(2 * math.pi * sig**2) + sum(
        (y - p) ** 2 for y, p in zip(obs, Bn)
    ) / (2 * sig**2)
    if not math.isfinite(nll):
        raise ValueError("non-finite likelihood")
    return {
        "times": ts,
        "max_error": float(max_error),
        "max_mass_error": float(max_mass_error),
        "observations": [float(x) for x in obs],
        "predictions": [float(x) for x in Bn],
        "nll": float(nll),
    }
