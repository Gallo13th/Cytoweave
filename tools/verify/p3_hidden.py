"""Fixed synthetic controls. Candidate prediction never receives the truth label."""

from dataclasses import replace
from pathlib import Path
import json, sys
import numpy as np
from scipy.integrate import solve_ivp
from cytoweave.mechanism_comparison import assess, pair_report
from cytoweave.mechanism_candidate import Hypothesis, Prediction, compile_candidate
from cytoweave.pathway import EvidenceRecord
from cytoweave.specs import EntitySpec
from cytoweave.reaction import reaction_drift
from .exchange_native import build_model


def integrate(rhs, initial, times, method="DOP853"):
    sol = solve_ivp(
        rhs,
        (0.0, times[-1]),
        initial,
        t_eval=times,
        method=method,
        rtol=1e-10,
        atol=1e-11,
    )
    if not sol.success or not np.isfinite(sol.y).all():
        raise RuntimeError(sol.message)
    return sol.y.T


def refit(predict, truth, initials, index, bounds):
    """Fit one free parameter on the first initial condition. Freeze before validation."""
    from scipy.optimize import minimize_scalar

    train = truth(True, initials[0])[:, index]

    def loss(theta):
        residual = predict(theta, initials[0])[:, index] - train
        return float(residual @ residual)

    fit = minimize_scalar(
        loss, bounds=bounds, method="bounded", options={"xatol": 1e-10}
    )
    if not fit.success or not np.isfinite(fit.fun):
        raise ArithmeticError(fit.message)
    validation = truth(True, initials[1])[:, index]
    y = predict(fit.x, initials[1])[:, index]
    if not np.allclose(y, validation, atol=1e-4, rtol=1e-7):
        raise ArithmeticError("validation")
    return dict(
        estimate=float(fit.x),
        training_sse=float(fit.fun),
        validation_max_error=float(max(abs(y - validation))),
        bounds=bounds,
    )


def analytic():
    m = build_model()
    from cytoweave.rates import mass_action

    m = replace(
        m,
        entities=(EntitySpec("cell", "cell_type"),),
        parameters=(*m.parameters, replace(m.parameters[0], id="back")),
        channels=(
            replace(
                m.channels[0],
                rate_dag=mass_action("forward", {"A": 1}, "k", form="power_law"),
            ),
        ),
    )
    hypothesis = Hypothesis(
        "reverse",
        "synthetic",
        "B",
        "A",
        "back",
        "proposal",
        Prediction("B", 2.0, "forward_only", -1),
    )
    source = EvidenceRecord("proposal", "analytic design", "1", "E0")
    child, record, audit = compile_candidate(m, hypothesis, source, context="synthetic")
    if not audit["screen"]["passed"]:
        raise ValueError(audit)
    times = np.array([0.5, 1.0, 2.0, 4.0])

    def simulate(edge, scale, wrong, initial):
        params = {"k": 0.25, "back": 0.3 if wrong else 0.15}
        return integrate(
            lambda t, x: reaction_drift(child if edge else m, x, params, t),
            np.array(initial) * scale,
            times,
        )

    def truth(edge, initial):
        a, b = initial
        rate = 0.25 + (0.15 if edge else 0)
        ss = 0.25 * (a + b) / rate
        y = ss + (b - ss) * np.exp(-rate * times)
        return np.column_stack((a + b - y, y))

    return battery(simulate, truth, ([2.0, 0.0], [1.0, 1.0]), 1, 2, times) | dict(
        audit=audit,
        parent=record.parent_digest,
        child=record.child_digest,
        refit=refit(
            lambda k, x: integrate(
                lambda t, y: reaction_drift(child, y, {"k": 0.25, "back": k}, t),
                x,
                times,
            ),
            truth,
            ([2.0, 0.0], [1.0, 1.0]),
            1,
            (0.01, 2.0),
        ),
    )


def published(path):
    from .mapk_replay import replay, reference_rhs

    ref = replay(path)
    params = {k: v for group in ref["local_parameters"] for k, v in group.items()}
    x = ref["raw_initial"]
    times = np.array([10.0, 30.0, 60.0, 100.0])

    def simulate(edge, scale, wrong, initial):
        q = {
            k: v if k == "n" or k.startswith("k") else scale * v
            for k, v in params.items()
        }
        if wrong:
            q["Ki"] *= 2.0
        return integrate(
            reference_rhs(q, float(edge)), np.array(initial) * scale, times
        )

    def truth(edge, initial):
        if edge and initial == x:
            return np.array(ref["AST_trajectory"])[times.astype(int)]
        return integrate(reference_rhs(params, float(edge)), initial, times, "Radau")

    changed = x.copy()
    changed[5] -= 50.0
    changed[7] += 50.0
    return battery(simulate, truth, (x, changed), 7, 2, times) | dict(
        accession="BIOMD0000000010",
        refit=refit(
            lambda k, initial: integrate(
                reference_rhs(params | {"Ki": k}), initial, times
            ),
            truth,
            (x, changed),
            7,
            (1.0, 100.0),
        ),
    )


def battery(simulate, truth, initials, index, pool, times):
    # Two independent initial conditions. The second trajectory never determines the fit grid.
    pred = {
        name: [simulate(edge, scale, wrong, x) for x in initials]
        for name, edge, scale, wrong in (
            ("edge", True, 1.0, False),
            ("null", False, 1.0, False),
            ("scaled", True, 2.0, False),
            ("wrong", True, 1.0, True),
        )
    }
    true = {edge: [truth(edge, x) for x in initials] for edge in (False, True)}

    def obs(paths, mode="direct", gain=1.0):
        return [
            (
                a[:, :pool].sum(axis=1) if mode == "total" else gain * a[:, index]
            ).tolist()
            for a in paths
        ]

    base = {k: obs(pred[k]) for k in ("edge", "null")}
    # Same signal from a different calibration and absolute amount.
    doubled = obs(pred["scaled"], gain=0.5)
    results = {}

    def case(label, options, readings, expected, closed=True, negative=False):
        decision = assess(options, *readings, closed=closed)
        results[label] = decision | dict(
            expected=expected,
            negative=negative,
            train=readings[0],
            validation=readings[1],
            false_unique=decision["selected"] is not None
            and decision["selected"] != expected,
        )

    signal = obs(true[True])
    case("edge_present", base, signal, "edge")
    case("no_hidden_edge", base, obs(true[False]), "null", negative=True)
    case("equivalent", base | {"gauge": doubled}, signal, None, negative=True)
    case("missing_truth", {"null": base["null"]}, signal, None, False, True)
    case(
        "wrong_prior",
        {"wrong": obs(pred["wrong"]), "null": base["null"]},
        signal,
        None,
        False,
        True,
    )
    case(
        "wrong_readout",
        {k: obs(pred[k], gain=1.5) for k in base},
        signal,
        None,
        False,
        True,
    )
    case(
        "readout_competition",
        base | {"wrong_readout": obs(pred["edge"], gain=1.5)},
        signal,
        "edge",
    )
    totals = {k: obs(pred[k], "total") for k in base}
    case("missing_observable", totals, obs(true[True], "total"), None, negative=True)
    case(
        "wrong_parameters_same_prediction",
        {"gauge": doubled},
        signal,
        None,
        False,
        True,
    )
    case("tool_failure", base | {"undecided": None}, signal, None, negative=True)
    # Use the analytic symmetry, not a floating-point near-equality, for the identical law.
    if not np.allclose(doubled, signal, atol=1e-4, rtol=1e-7):
        raise ArithmeticError("symmetry")
    y = signal[0][-1]
    risk = pair_report(
        signal[0],
        signal[0],
        {"absolute": (y, 2 * y), "readout": (y, y)},
        {"absolute_anchor": ([y], [2 * y]), "repeat": (signal[0], signal[0])},
        1.0,
    )
    risk["edge_vs_null"] = pair_report(
        base["edge"][0],
        base["null"][0],
        {"endpoint": (base["edge"][1][-1], base["null"][1][-1])},
        {
            "measure_state": (base["edge"][1], base["null"][1]),
            "repeat_total": (totals["edge"][0], totals["edge"][0]),
        },
        1.0,
    )
    negatives = [r for r in results.values() if r["negative"]]

    def rate(rows):
        return sum(r["false_unique"] for r in rows) / len(rows)

    return dict(
        cases=results,
        risk=risk,
        times=times.tolist(),
        initials=initials,
        false_unique_rate=rate(results.values()),
        negative_rate=rate(negatives),
        negative_count=len(negatives),
    )


def verify(report):
    for suite in report.values():
        if (
            len(suite["cases"]) != 10
            or suite["negative_count"] != 8
            or suite["false_unique_rate"] != 0
        ):
            raise AssertionError("control coverage or false selection")
        if (
            suite["risk"]["next_design"] != "absolute_anchor"
            or suite["risk"]["edge_vs_null"]["next_design"] != "measure_state"
        ):
            raise AssertionError("distinguishing design")
        if suite["cases"]["wrong_parameters_same_prediction"]["compatible"] != [
            "gauge"
        ]:
            raise AssertionError("scale witness")
        for name, row in suite["cases"].items():
            if row["selected"] != row["expected"]:
                raise AssertionError((name, row))
            if (
                name in ("equivalent", "missing_observable")
                and len(row["compatible"]) < 2
            ):
                raise AssertionError(name)
            if (
                name in ("missing_truth", "wrong_prior", "wrong_readout")
                and row["compatible"]
            ):
                raise AssertionError(name)


if __name__ == "__main__":
    report = dict(analytic=analytic(), mapk=published(Path(sys.argv[1])))
    print(json.dumps(report, allow_nan=False))
    verify(report)
