"""Predeclared P2 numerical equivalence and model selection, training files only."""

from pathlib import Path
import json
import sys
import tempfile
import numpy as np
from cytoweave.transfer_inference import Transfer
from .exchange_petab import PROBLEM_YAML
from .exchange_sbml import write_model, check_model


def sample(native, seed=20261222):
    lo, hi, n = 0.01, 2.0, 2001
    grid = np.linspace(lo, hi, n)
    nll = np.array([float(native.objective(float(k))[0]) for k in grid], float)
    if not np.all(np.isfinite(nll)):
        raise ValueError("objective returned non-finite NLL")

    mn = float(nll.min())
    tw = np.ones(n)
    tw[0] = tw[-1] = 0.5  # trapezoidal weights; uniform prior
    p = tw * np.exp(-(nll - mn))
    p /= p.sum()

    rng = np.random.default_rng(seed)
    draws = grid[rng.choice(n, size=4000, replace=True, p=p)]
    q = np.quantile(draws, [0.025, 0.5, 0.975])

    step = float(grid[1] - grid[0])
    ok = (nll - mn) <= 0.5 * 3.841459  # 2*dNLL <= chi2_1,0.95
    idx = np.flatnonzero(ok)
    plo, phi = float(grid[idx[0]]), float(grid[idx[-1]])
    eps = step * 1.000001

    return {
        "posterior_quantiles": {
            "q025": float(q[0]),
            "q50": float(q[1]),
            "q975": float(q[2]),
        },
        "max_grid_step": step,
        "profile_interval_95_lr": [plo, phi],
        "clipping_flags": {
            "profile_lower_at_bound": bool(plo <= lo + eps),
            "profile_upper_at_bound": bool(phi >= hi - eps),
            "q025_at_lower_bound": bool(q[0] <= lo + eps),
            "q975_at_upper_bound": bool(q[2] >= hi - eps),
        },
        "warning": "Coarse grid approximation and finite posterior draws; not calibrated coverage.",
    }


def training(folder):
    import petab.v1 as pt

    write_model(folder / "model.xml")
    if check_model(folder / "model.xml") != (2.0, 0.0, 0.25):
        raise ValueError("initial or nominal mismatch")
    files = {
        "problem.yaml": PROBLEM_YAML,
        "conditions.tsv": "conditionId\nc0\n",
        "parameters.tsv": "parameterId\tparameterScale\tlowerBound\tupperBound\testimate\tnominalValue\nk\tlin\t0.01\t2\t1\t0.25\n",
        "observables.tsv": "observableId\tobservableFormula\tnoiseFormula\tnoiseDistribution\tobservableTransformation\nobsB\tB\t0.1\tnormal\tlin\n",
        "measurements.tsv": "observableId\tsimulationConditionId\tmeasurement\ttime\nobsB\tc0\t0\t0\nobsB\tc0\t0.42\t1\nobsB\tc0\t0.46\t1\n",
    }
    for f, content in files.items():
        (folder / f).write_text(content)
    problem = pt.Problem.from_yaml(str(folder / "problem.yaml"))
    if pt.lint_problem(problem):
        raise ValueError("lint failed")
    df = problem.measurement_df
    row = problem.parameter_df.loc["k"]
    obs = problem.observable_df.loc["obsB"]
    if (
        row.parameterScale != "lin"
        or (row.lowerBound, row.upperBound, row.nominalValue, row.estimate)
        != (0.01, 2.0, 0.25, 1)
        or obs.observableFormula != "B"
        or float(obs.noiseFormula) != 0.1
        or obs.noiseDistribution != "normal"
        or obs.observableTransformation != "lin"
        or list(df.time) != [0.0, 1.0, 1.0]
        or set(df.observableId) != {"obsB"}
    ):
        raise ValueError("PEtab semantics changed")
    return Transfer(df["time"], df["measurement"])


def compare(native, external):
    from .exchange_native import build_model
    from cytoweave.reaction import reaction_drift
    from scipy.integrate import solve_ivp

    model = build_model()
    limits = np.array([1e-7, 1e-6, 1e-5, 1e-4, 1e-4])
    errors = []
    for k in (0.1, 0.25, 0.8):
        y, s = external.run(k)
        sol = solve_ivp(
            lambda t, x: reaction_drift(model, x, {"k": k}, t),
            (0.0, 1.0),
            (2.0, 0.0),
            method="DOP853",
            rtol=1e-11,
            atol=1e-11,
            dense_output=True,
        )
        if not sol.success or not np.allclose(
            y, sol.sol(native.times)[1], rtol=0, atol=1e-7
        ):
            raise ArithmeticError("native drift")
        l, g = external.objective(k, native.values)
        nl, ng = native.objective(k)
        h = 1e-6
        fd = (
            external.objective(k + h, native.values)[0]
            - external.objective(k - h, native.values)[0]
        ) / (2 * h)
        err = np.array(
            [
                max(abs(y - native.predict(k))),
                max(abs(s - native.sensitivity(k))),
                abs(l - nl),
                abs(g - ng),
                abs(g - fd),
            ]
        )
        if not np.all(err <= limits):
            raise ArithmeticError((k, err))
        errors.append(err.tolist())
    return errors


def fit(native, external):
    import pypesto
    import pypesto.optimize as opt

    def pair(x):
        l, g = external.objective(float(x[0]), native.values)
        return l, np.array([g])

    problem = pypesto.Problem(
        objective=pypesto.Objective(fun=pair, grad=True),
        lb=np.array([0.01]),
        ub=np.array([2.0]),
    )
    records = []
    for start in (0.05, 0.5, 1.5):
        a = native.fit(start)
        result = opt.ScipyOptimizer(
            method="L-BFGS-B", options={"maxiter": 300}
        ).minimize(problem=problem, x0=np.array([start]), id=str(start))
        b = dict(
            k=float(result.x[0]),
            nll=float(result.fval),
            exitflag=int(result.exitflag),
            message=str(result.message),
        )
        if not (
            a["success"]
            and b["exitflag"] == 0
            and abs(a["k"] - b["k"]) <= 1e-5
            and abs(a["nll"] - b["nll"]) <= 1e-5
        ):
            raise ArithmeticError((a, b))
        records.append(dict(start=start, native=a, external=b))
    failed = opt.ScipyOptimizer(method="L-BFGS-B", options={"maxiter": 0}).minimize(
        problem=problem, x0=np.array([0.5]), id="forced"
    )
    if failed.exitflag == 0:
        raise ArithmeticError("forced stop was not reported")
    return records, dict(exitflag=int(failed.exitflag), message=str(failed.message))


def select(folder, native, best):
    from petab_select import Model, Criterion
    from petab_select.analyze import get_best

    models = []
    table = {}
    for i, (name, k) in enumerate([("fixed", 0.25), ("free", best["k"])]):
        model = Model(
            model_subspace_id="transfer",
            model_subspace_indices=[i],
            model_subspace_petab_yaml=folder / "problem.yaml",
            model_id=name,
            parameters={"k": "estimate" if i else k},
        )
        nll = best["nll"] if i else native.objective(k)[0]
        model.set_criterion(Criterion.NLLH, nll)
        aic = model.get_criterion(Criterion.AIC)
        if not abs(aic - (2 * nll + 2 * i)) < 1e-8:
            raise ArithmeticError("AIC")
        table[name] = dict(k=k, nll=nll, aic=float(aic), dimension=i)
        models.append(model)
    winner = get_best(models, criterion=Criterion.AIC).model_id
    if winner != min(table, key=lambda n: table[n]["aic"]):
        raise ArithmeticError("selection")
    return dict(candidates=table, winner=winner)


def train(folder):
    from .p2_amici import External

    native = training(folder)
    external = External(folder / "model.xml", folder / "build", native.times)
    errors = compare(native, external)
    records, stopped = fit(native, external)
    failed = native.fit(0.5, maxiter=0)
    if failed["success"]:
        raise ArithmeticError("missing failure")
    best = min((r["external"] for r in records), key=lambda r: r["nll"])
    selection = select(folder, native, best)
    return dict(
        times=native.times.tolist(),
        measurements=native.values.tolist(),
        errors=errors,
        starts=records,
        forced_stop=failed,
        external_stop=stopped,
        profile=sample(native),
        selection=selection,
    )


def evaluate(selection, t, y):
    if t <= 1:
        raise ValueError("training time")
    k = selection["candidates"][selection["winner"]]["k"]
    pred = float(Transfer([t], [y]).predict(k)[0])
    return dict(time=t, measured=y, predicted=pred, absolute_error=abs(pred - y))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        result = train(Path(tmp))
        result["holdout"] = evaluate(result["selection"], 4.0, 1.27)
        Path(sys.argv[1]).write_text(json.dumps(result, indent=2, allow_nan=False))
