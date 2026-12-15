"""Synthetic birth–death reference. Run with python -m cytoweave.reference_cell."""

import argparse
import json
import platform

import numpy as np
import scipy

from . import backends as be
from .claims import ClaimRequest, validate_mechanism_claims
from .constraints import evaluate_constraints, positivity
from .errors import ContractError
from .examples import birth_death_problem, self_repressing_gene_problem
from .interventions import apply_problem_override
from .lifecycle import add_constraint
from .mechanism import declare_explicit_simulation
from .observation import binomial_thinning_kernel, bind_observation, observe
from .specs import InterventionDirective, stable_digest

N0, BIRTH, DEATH, CAPTURE = 12, 8.0, 0.5, 0.65
SEED = 20261214
GRID = (0.0, 0.5, 1.0)
BUDGETS = {"quick": (128, 512), "offline": (2048, 8192)}


def reference_problem():
    base = birth_death_problem(k_birth=BIRTH, k_death=DEATH, x0=N0, output_grid=GRID)
    kernel = binomial_thinning_kernel("capture", ("X",), CAPTURE, observed_axes=("member", "time"))
    model = add_constraint(bind_observation(base.model, kernel),
                           positivity("nonnegative", hardness="HARD"))
    sources = {name: "synthetic birth-death v1/" + name
               for name in ("birth", "death", "k_birth", "k_death", "capture")}
    return declare_explicit_simulation(base.updated(model=model), sources=sources)


def intervene(problem, birth):
    directive = InterventionDirective("override", "constant-birth", (("parameter", "k_birth"),),
                                      "set_param", birth)
    return apply_problem_override(problem, directive)


def moments(t, birth=BIRTH):
    """Mean, variance and Var[(X - E X)^2] at time t."""
    p = np.exp(-DEATH * np.asarray(t))
    immigration = birth / DEATH * (1 - p)
    var = N0 * p * (1 - p) + immigration
    k4 = N0 * p * (1 - p) * (1 - 6 * p * (1 - p)) + immigration
    return N0 * p + immigration, var, k4 + 2 * var**2


def ssa_check(counts):
    # Four pre-specified tests, no independence assumption across times.
    mean, var, var_square = moments(GRID[1:])
    observed = np.stack([counts[:, 1:].mean(0), ((counts[:, 1:] - mean)**2).mean(0)])
    expected = np.stack([mean, var])
    radius = np.sqrt(4 * np.stack([var, var_square]) / (0.01 * len(counts)))
    return dict(observed=observed.tolist(), expected=expected.tolist(), radius=radius.tolist(),
                passed=bool(np.all(np.abs(observed - expected) <= radius)))


def cle_terminal(dw):
    """Two-channel Euler–Maruyama on [0,1]. Inputs already have variance h."""
    paths, steps, channels = dw.shape
    if channels != 2 or steps == 0 or not np.isfinite(dw).all():
        raise ValueError("expected finite increments [path, step, birth/death]")
    x = np.full(paths, float(N0))
    for noise in dw.transpose(1, 0, 2):
        active = np.isfinite(x)
        death = DEATH * x[active]
        x[active] += ((BIRTH - death) / steps + np.sqrt(BIRTH) * noise[active, 0]
                      - np.sqrt(death) * noise[active, 1])
        x[x < 0] = np.nan
    return x


def em_moments(steps):
    """Formal unrestricted moment recurrence, not a conditional-on-survival law."""
    m, v = float(N0), 0.0
    a = 1 - DEATH / steps
    for _ in range(steps):
        v = a*a*v + (BIRTH + DEATH*m) / steps
        m = a*m + BIRTH / steps
    return m, v


def coupled_cle(paths, seed):
    fine = np.random.default_rng(seed).standard_normal((paths, 32, 2)) * np.sqrt(1/32)
    rows = []
    previous = None
    for steps in (8, 16, 32):
        dw = fine.reshape(paths, steps, 32 // steps, 2).sum(2)
        x = cle_terminal(dw)
        exits = int(np.count_nonzero(~np.isfinite(x)))
        rms = None
        if previous is not None and not exits and np.isfinite(previous).all():
            rms = float(np.sqrt(np.mean((x - previous)**2)))
        mean, var = em_moments(steps)
        rows.append(dict(steps=steps, exits=exits, exit_rate=exits/paths, rms_vs_coarser=rms,
                         formal_mean=mean, formal_variance=var,
                         sample_mean=None if exits else float(x.mean()),
                         sample_variance=None if exits else float(x.var(ddof=1))))
        previous = x
    return rows, float(previous[0])


def _hard(compiled, result):
    if isinstance(result, be.IncompleteResult):
        raise RuntimeError(f"incomplete native trajectory: {result.reason}")
    report = evaluate_constraints(compiled, result)
    if not report.blocks or not report.ok:
        raise RuntimeError("nonnegativity constraint failed or unavailable")


def _ensemble(problem, size, latent_seed, capture_seed):
    compiled = be.compile(problem, "SSA")
    sim = be.simulate(compiled, rng=latent_seed, ensemble_size=size)
    for member in sim.members:
        _hard(compiled, member)
    sample = observe(problem.model.observations[0], sim, None, capture_seed)
    counts = sim.states[:, :, 0]
    if not np.all((0 <= sample.values) & (sample.values <= counts)):
        raise RuntimeError("invalid capture counts")
    return counts, sample.values[:, -1]


def predict(train_x, train_y, control_mean, treated_mean):
    if (train_x.shape != train_y.shape or train_x.ndim != 1
            or not np.issubdtype(train_x.dtype, np.integer)
            or not np.issubdtype(train_y.dtype, np.integer)
            or np.any(train_y < 0) or np.any(train_y > train_x)):
        raise ValueError("expected paired nonnegative counts with Y <= X")
    total = int(train_x.sum())
    if total <= 0:
        raise ValueError("capture not identifiable without calibration molecules")
    q = float(train_y.sum() / total)
    return dict(q_hat=q, treated_prediction=float(q * treated_mean),
                unchanged_baseline=float(q * control_mean))


def nonlinear_counterexample():
    """A two-point protein distribution exposes the nonlinear closure error."""
    p = self_repressing_gene_problem()
    sources = {c.id: "synthetic self-repression v1/" + c.id
               for c in (*p.model.parameters, *p.model.channels)}
    compiled = be.compile(declare_explicit_simulation(p, sources=sources), "ODE")
    rates = [float(be.drift(compiled, [0, x], 0.0)[0]) for x in (0, 20, 40)]
    return dict(mean_drift=(rates[0]+rates[2])/2, drift_at_mean=rates[1])


def formal_third_gap():
    """Jump minus diffusion third central moment, omitting boundary terms."""
    p = np.exp(-DEATH)
    return float((BIRTH - DEATH*N0) * (p - p**3) / (2*DEATH))


def run(profile="quick"):
    size, paths = BUDGETS[profile]
    names = ("train_x", "train_y", "test_x", "test_y", "cle")
    streams = dict(zip(names, np.random.SeedSequence(SEED).spawn(len(names)), strict=True))
    base = reference_problem()
    treated = intervene(base, BIRTH / 2)
    null = intervene(treated, BIRTH)
    odes, digests = [], []
    for problem in (base, treated, null):
        compiled = be.compile(problem, "ODE")
        result = be.simulate(compiled, rng=SEED)
        _hard(compiled, result)
        odes.append(result.states[:, 0])
        digests.append(compiled.digest)
    exact = np.array([moments(GRID, b)[0] for b in (BIRTH, BIRTH/2)])
    train, y = _ensemble(base, size, streams["train_x"], streams["train_y"])
    check = ssa_check(train)
    forecast = predict(train[:, -1], y, odes[0][-1], odes[1][-1])
    # Freeze the estimated capture and both forecasts before sampling test labels.
    forecast_digest = stable_digest(forecast)
    test, held = _ensemble(treated, size, streams["test_x"], streams["test_y"])
    actual = float(held.mean())
    rows, first = coupled_cle(paths, streams["cle"])
    cle = be.compile(base, "CLE", {"method": "euler_maruyama", "dt": 1/32})
    native = be.simulate(cle, rng=streams["cle"])
    _hard(cle, native)
    request = ClaimRequest("reference", ("time_role",), ("synthetic_simulation",))
    gate = validate_mechanism_claims(base, [request], {"time_role": True})
    try:
        validate_mechanism_claims(base, [ClaimRequest("causality", ())], {})
    except ContractError as exc:
        refusal = exc.report.errors[0].code
    else:
        refusal = None
    nonlinear = nonlinear_counterexample()
    checks = dict(nonclosure=nonlinear == {"mean_drift": 6.0, "drift_at_mean": 5.0},
                  ode=bool(np.allclose(odes[:2], exact, rtol=1e-7, atol=1e-9)),
                  restoration=bool(null.problem_digest == base.problem_digest and np.array_equal(odes[0], odes[2])),
                  ssa=check["passed"], native_cle=bool(np.isclose(first, native.states[-1, 0],
                                                                  rtol=0, atol=1e-12)),
                  complete_cle=all(row["exits"] == 0 for row in rows),
                  synthetic_gate=gate.ok, causal_refused=refusal == "E-CLAIM-001")
    return dict(schema="reference-cell/v1", profile=profile, synthetic_only=True,
                environment=dict(python=platform.python_version(), numpy=np.__version__,
                                 scipy=scipy.__version__),
                status="PASS" if all(checks.values()) else "FAIL", checks=checks,
                hard_checked_trajectories=2*size + len(odes) + 1,
                seed=SEED, spawn_keys={k: list(v.spawn_key) for k, v in streams.items()},
                parameters=dict(initial=N0, birth_per_s=BIRTH, treated_birth_per_s=BIRTH/2,
                                death_per_s=DEATH, capture=CAPTURE),
                time_s=list(GRID), ssa_members_per_group=size, cle_paths=paths,
                problem_digests=[base.problem_digest, treated.problem_digest],
                ode_digests=digests, ode=np.array(odes[:2]).tolist(),
                ode_max_error=float(np.max(np.abs(odes[:2]-exact))),
                solver=dict(ode=dict(compiled.solver), cle=dict(cle.solver)),
                nonlinear=nonlinear, formal_third_gap=formal_third_gap(),
                ssa=check, cle=rows, native_cle_terminal=float(native.states[-1, 0]),
                train_digest=stable_digest([train.tolist(), y.tolist()]),
                holdout_digest=stable_digest([test.tolist(), held.tolist()]),
                forecast_digest=forecast_digest, forecast=forecast,
                observed_mean=actual, observed_se=float(held.std(ddof=1)/np.sqrt(size)),
                prediction_error=abs(actual-forecast["treated_prediction"]),
                baseline_error=abs(actual-forecast["unchanged_baseline"]),
                causal_refusal=refusal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=BUDGETS, default="quick")
    report = run(parser.parse_args().profile)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if report["status"] == "PASS" else 1)
