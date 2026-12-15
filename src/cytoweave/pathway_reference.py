"""P1.2: two independent offline pathway checks. Synthetic kinetics and fitted synthetic outcomes."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid

from . import backends, stage_h_pathway as h, stage_o_3b_fit as fit, stage_o_erk_solver as erk
from .constraints import evaluate_constraints, linear_conservation
from .errors import ContractError
from .mechanism import declare_explicit_simulation
from .reaction import state_change_matrix

STATES = ("Glc", "G6P", "F6P", "F16BP")
CHANNELS = ("R-HSA-70420", "R-HSA-70471", "R-HSA-70467",
            "boundary-glucose-supply", "boundary-f16bp-sink")
WIRING = ((-1, 0, 0, 1, 0), (1, -1, 0, 0, 0),
          (0, 1, -1, 0, 0), (0, 0, 1, 0, -1))


def validate_ports(problem):
    model = problem.model
    if model.state_order != STATES or model.channel_order != CHANNELS:
        raise ValueError("unexpected state or channel order")
    if (len(model.variables) != 4 or {v.id for v in model.variables} != set(STATES)
            or any(v.entity_id != v.id or v.unit != "mM" for v in model.variables)):
        raise ValueError("each pool must have one matching entity in mM")
    if not np.array_equal(state_change_matrix(model), WIRING):
        raise ValueError("unexpected pathway wiring")
    rates = {c.id: c.rate_dag for c in model.channels}
    if tuple(rates[key] for key in CHANNELS[3:]) != h._boundary_rate_dags():
        raise ValueError("inconsistent boundary rate law")
    units = {p.id: p.unit for p in model.parameters}
    for role, channel, state, name, unit in (
        ("source", CHANNELS[3], "Glc", "j_glucose_in", "mM/s"),
        ("sink", CHANNELS[4], "F16BP", "k_sink", "1/s"),
    ):
        port = problem.boundary[role]
        if (port["channel"], port["state"], port["parameter"], port["unit"], port["value"],
                units[name]) != (channel, state, name, unit, problem.parameter_bindings[name], unit):
            raise ValueError(f"inconsistent {role} port")


def closed_slice(problem):
    """Remove boundary channels, owners and bindings, retaining internal kinetics."""
    validate_ports(problem)
    model = problem.model
    boundary_ids = {"j_glucose_in", "k_sink"}
    block, = model.blocks
    invariant = linear_conservation("hexose_total", [[1, 1, 1, 1]], hardness="HARD",
                                    tolerance=1e-8, unit="mM")
    model = model.updated(
        channels=tuple(c for c in model.channels if c.id in CHANNELS[:3]),
        channel_order=CHANNELS[:3],
        blocks=(block.updated(contributions=CHANNELS[:3]),),
        parameters=tuple(p for p in model.parameters if p.id not in boundary_ids),
        provenance=tuple(r for r in model.provenance if r.get("role") != "boundary"),
        constraints=(*model.constraints, invariant),
    )
    return problem.updated(
        model=model, boundary={}, context={**problem.context, "boundary": ()},
        parameter_bindings={k: v for k, v in problem.parameter_bindings.items() if k not in boundary_ids},
        approximations=tuple(a for a in problem.approximations if a.id != "stage-h-boundary-closure"),
    )


def _simulate(problem):
    context = {**problem.context, "data_role": "synthetic",
               "original_data_role": problem.context["data_role"]}
    sources = {c.id: context["overlay_digest"] for c in (*problem.model.channels, *problem.model.parameters)}
    for name in ("j_glucose_in", "k_sink", *CHANNELS[3:]):
        if name in sources:
            sources[name] = "stage_h_problem/default_boundary"
    marked = declare_explicit_simulation(problem.updated(context=context), sources=sources)
    compiled = backends.compile(marked, "ODE")
    result = backends.simulate(compiled, rng=0)
    if not isinstance(result, backends.SimulationResult):
        raise RuntimeError("incomplete pathway trajectory")
    report = evaluate_constraints(compiled, result)
    if not report.blocks or not report.ok:
        raise RuntimeError("failed pathway constraints")
    return compiled, result


def open_residual(t, x, j, k):
    net = j - k * x[:, 3]
    return x.sum(axis=1) - x[0].sum() - cumulative_trapezoid(net, t, initial=0.)


def balance(fixture):
    demo = h.run_stage_h_demo(fixture_dir=fixture)
    p = demo.problem
    validate_ports(p)
    oc, opened = _simulate(p)
    cc, closed = _simulate(closed_slice(p))
    t, x = opened.time, opened.states
    j, k = (p.parameter_bindings[name] for name in ("j_glucose_in", "k_sink"))
    errors = [float(np.max(np.abs(open_residual(t[::n], x[::n], j, k)))) for n in (4, 2, 1)]
    drift = float(np.max(np.abs(closed.states.sum(1) - closed.states[0].sum())))
    checks = dict(exact=demo.conservation.exact, rhs=demo.conservation.rhs_residual_max <= 1e-10, closed=drift <= 1e-8, opened=errors[-1] <= 1e-8,
                  replay=bool(np.array_equal(opened.states, demo.result.states)))
    return dict(checks=checks, structure=demo.structure.structure_digest, overlay=demo.overlay.digest,
                open_problem=oc.problem_digest, closed_problem=cc.problem_digest,
                states=list(STATES), channels=list(CHANNELS), matrix=WIRING, source_mM_s=j, sink_per_s=k,
                rhs_error=demo.conservation.rhs_residual_max, closed_error=drift, open_errors=errors,
                dt_s=[float(t[n]-t[0]) for n in (4, 2, 1)], time_s=t[::10].tolist(),
                open_mM=x[::10].tolist(), closed_mM=closed.states[::10].tolist(),
                net_integral_mM=cumulative_trapezoid(j-k*x[:, 3], t, initial=0.)[::10].tolist())


def analytic_erk(a, c, g):
    """Independent solution for nonnegative basal DUSP6 expression."""
    if not np.isfinite([a, c, g]).all() or not 0 <= c <= 1 or not 0 <= g <= 10:
        raise ValueError("invalid feedback inputs")
    return float(np.clip(max((a - g*c)/(1 + g), a - g), 0, 1))


def probes():
    doses = np.array([0., .01, .1, 1., 10., 100., 1e12])
    n = len(doses)
    activities = np.zeros((n, len(fit.FEATURE_IDS)))
    for gene, value in (("egfr", .6), ("map2k1", .2), ("mapk1", .05), ("dusp6", .1)):
        activities[:, fit.FEATURE_IDS.index(f"erk_{gene}_expression_z")] = value
    cell = fit._cell_state_from_activities(activities[0])
    rows = []
    for g in (0., .5, 10.):
        vehicle = fit._vehicle_erk(activities, feedback_gain=g)
        for target in ("RAF", "MEK"):
            mask = np.full(n, target == "RAF")
            exposed = fit._forward_readout(
                activities, compound_index=np.zeros(n, dtype=int), target_is_raf=mask,
                target_is_mek=~mask, doses=doses, log10_potency=np.zeros(1),
                e_max=np.ones(1), feedback_gain=g)
            for d, x, v in zip(doses, exposed, vehicle, strict=True):
                result = erk.erk_dose_response_delta(
                    cell, target_node=target, e_max=1., k_uM=1., dose_uM=float(d),
                    amplitude=1., scales=erk.ERKNodeScales(dusp6_inhibits_erk=g))
                node = result.exposed.activity
                raf = .6/(1+d) if target == "RAF" else .6
                mek = raf + .2 if target == "RAF" else .8/(1+d)
                expected = analytic_erk(mek + .05, .1, g)
                baseline = analytic_erk(.85, .1, g)
                error = np.max(np.abs([node("RAF")-raf, node("MEK")-mek,
                                       node("ERK")-expected, x-expected, v-baseline,
                                       result.vehicle.activity("ERK")-baseline,
                                       result.delta-(x-v)]))
                rows.append(dict(gain=g, target=target, dose_ratio=float(d),
                                 delta=result.delta, vector_delta=float(x-v),
                                 error=float(error), residual=max(result.exposed.feedback_residual,
                                                                  result.vehicle.feedback_residual)))
    return rows


def rejection(operation):
    try:
        operation()
    except ContractError as exc:
        return exc.report.errors[0].code
    return None


def feedback(fixture):
    erk.verify_erk_structure()
    flipped = tuple((u, v, -s if (u, v) == ("DUSP6", "ERK") else s)
                    for u, v, s in erk.ERK_EDGE_SIGNS)
    edge = rejection(lambda: erk.verify_erk_structure(sign_table=flipped))
    rows = probes()
    study = fit.simulate_synthetic_study(fixture_root=fixture)
    config = fit.FitConfig(profile_grid=0, n_starts=2)
    ds = fit.build_fit_dataset(study.dataset, panel=study.panel, contract=study.contract,
                               snapshot_digest=study.contract.data.digest, config=config)
    if not (study.synthetic_only and ds.synthetic_only and not study.network_used):
        raise RuntimeError("expected offline synthetic contract")
    two = fit.fit_two_arms(ds, config=config)
    if any(item is None or item.status != fit.STATUS_READY for item in (two, two.arm_a, two.arm_b)):
        raise RuntimeError("both synthetic arms must be ready")
    errors, refusals = {}, {}
    for name, arm in (("A", two.arm_a), ("B", two.arm_b)):
        params = arm.parameters
        outputs = []
        for backend in ("solver", "vectorised"):
            outputs.append(fit.predict_table(ds, params, ds.holdout, backend=backend))
            invalid = replace(params, feedback_gain=11.)
            refusals[name + "/" + backend] = rejection(
                lambda: fit.predict_table(ds, invalid, ds.holdout, backend=backend))
        errors[name] = float(np.max(np.abs(outputs[0]-outputs[1])))
    checks = dict(wiring=edge == "E-EVIDENCE-001",
                  domain=all(code == "E-NUM-001" for code in refusals.values()),
                  holdout=all(e <= 1e-10 for e in errors.values()),
                  nodes=all(r["error"] <= 1e-10 for r in rows),
                  residual=all(r["residual"] <= erk.FEEDBACK_RESIDUAL_LIMIT for r in rows),
                  zero=all(r["delta"] == r["vector_delta"] == 0 for r in rows if not r["dose_ratio"]))
    return dict(checks=checks, study=study.digest, contract=study.contract.digest,
                holdout_per_arm=len(ds.holdout), errors=errors, refusals=refusals,
                edge_rejection=edge, probes=rows)


def run(fixtures=None):
    root = Path(fixtures) if fixtures is not None else h.default_stage_h_fixture_dir().parent
    first = balance(root / "stage_h_human_glycolysis")
    second = feedback(root / "stage_o_data")
    passed = all(all(part["checks"].values()) for part in (first, second))
    return dict(schema="pathway-reference/v1", status="PASS" if passed else "FAIL",
                scope="Independent H synthetic kinetics and O-3b synthetic steady state",
                h=first, erk=second)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, help="Repository tests/fixtures directory")
    report = run(parser.parse_args().fixtures)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(int(report["status"] != "PASS"))
