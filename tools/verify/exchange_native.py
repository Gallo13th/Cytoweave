# tools/verify/exchange_native.py
"""Native reaction reconstruction and cross-validation for the fixed A -> B exchange."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from cytoweave.rates import RateDAG, mul, parameter, state
from cytoweave.reaction import reaction_drift
from cytoweave.specs import ModelSpec, ParameterSpec, ReactionSpec, VariableSpec

from . import exchange_petab as petab
from . import exchange_reference as reference
from . import exchange_sbml as sbml

TOL = 1e-9


def build_model():
    dag = RateDAG((parameter("k"), state("A"), mul("flux", "k", "A")), "flux")
    variables = tuple(
        VariableSpec(n, "cell", "state", "core", (), (), "mole", "nonnegative")
        for n in ("A", "B")
    )
    parameters = (
        ParameterSpec("k", "1/s", "positive", trainable=True, bounds=(0.01, 2.0)),
    )
    channels = (ReactionSpec("convert", {"A": 1}, {"B": 1}, dag, compartment="cell"),)
    return ModelSpec(
        variables=variables,
        parameters=parameters,
        channels=channels,
        state_order=("A", "B"),
        channel_order=("convert",),
    )


def audit(folder):
    folder = Path(folder)

    # Strict validation must happen before native reconstruction.
    with tempfile.TemporaryDirectory() as out:
        checked, rows = petab.roundtrip(folder, Path(out) / "reexport")
    a0, b0, k = checked
    model = build_model()
    times = np.asarray([r[0] for r in rows], dtype=float)

    # solve_ivp needs sorted unique t_eval; inverse mapping restores duplicates/order.
    uniq, inverse = np.unique(times, return_inverse=True)
    end = float(uniq[-1])
    if end == 0.0:
        unique_y = np.vstack((np.full(len(uniq), a0), np.full(len(uniq), b0)))
    else:
        sol = solve_ivp(
            lambda t, x: np.asarray(reaction_drift(model, x, {"k": k}, t), dtype=float),
            (0.0, end),
            (a0, b0),
            method="DOP853",
            t_eval=uniq,
            rtol=1e-11,
            atol=1e-13,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        unique_y = sol.y

    native = unique_y[:, inverse]  # shape (2, n), duplicates preserved
    decay = np.exp(-k * times)
    analytic = np.vstack((a0 * decay, b0 + a0 * (1.0 - decay)))

    ref = reference.verify(checked, rows)
    if not np.array_equal(np.asarray(ref["times"], dtype=float), times):
        raise ValueError("reference times must preserve the validated row times")
    ref_b = np.asarray(ref["predictions"])
    if (
        ref_b.shape != times.shape
        or not np.isfinite(native).all()
        or not np.isfinite(ref_b).all()
    ):
        raise ValueError("invalid trajectory")
    analytic_error = float(np.max(np.abs(native - analytic)))
    reference_error = float(np.max(np.abs(native[1] - ref_b)))
    reference_reported_error = float(ref["max_error"])
    reference_mass_error = float(ref["max_mass_error"])
    nonnegative_error = float(max(0.0, -np.min(native)))
    mass_error = float(np.max(np.abs(native[0] + native[1] - (a0 + b0))))

    worst = max(
        analytic_error,
        reference_error,
        reference_reported_error,
        reference_mass_error,
        nonnegative_error,
        mass_error,
    )
    if worst > TOL:
        raise ValueError(f"native cross-validation failed: {worst:.3e}")

    return {
        "ok": True,
        "fixture": "synthetic",
        "observations": ref["observations"],
        "roundtrip": True,
        "model_digest": model.model_digest,
        "times": times.tolist(),
        "predictions_B": native[1].tolist(),
        "max_error_analytic": analytic_error,
        "max_error_reference": reference_error,
        "max_error_reference_report": reference_reported_error,
        "max_mass_error": max(mass_error, reference_mass_error),
        "max_nonnegative_error": nonnegative_error,
        "nll": ref["nll"],
    }


def main():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        sbml.write_model(folder / "model.xml")
        petab.write_tables(folder)
        print(json.dumps(audit(folder), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
