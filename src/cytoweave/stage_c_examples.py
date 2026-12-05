"""Synthetic stage-C models with analytical or qualitative reference behaviour."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .dae import algebraic_balance
from .lifecycle import bind_problem
from .rates import RateDAG, add, hill_repress_node, mass_action, mul, parameter, state, sub
from .specs import (
    DAEInitial,
    EntitySpec,
    HistoryInitial,
    ModelBlock,
    ModelSpec,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    StateInitial,
    VariableSpec,
)


def linear_dae_problem(
    *,
    k: float = 2.0,
    gamma: float = 0.5,
    beta: float = 0.5,
    x0: float = 0.0,
    time_span: tuple[float, float] = (0.0, 4.0),
    output_grid: Sequence[float] | None = None,
) -> ProblemSpec:
    """Declare ``x'=k-z, 0=z-gamma*x-beta`` with a consistent initial value.

    The reduced equation is ``x'=k-beta-gamma*x`` and therefore has the exact
    solution ``x_ss+(x0-x_ss)*exp(-gamma*t)`` with
    ``x_ss=(k-beta)/gamma``.  All values are synthetic.
    """

    if output_grid is None:
        output_grid = tuple(time_span[0] + i * (time_span[1] - time_span[0]) / 200 for i in range(201))
    rate = RateDAG(
        (
            parameter("k", domain="nonnegative", unit="1/s"),
            state("Z", domain="nonnegative", unit="1/s"),
            sub("net", "k", "Z", unit="1/s"),
        ),
        "net",
        metadata={"formula": "k-z", "validity": "nonnegative on the demonstrated slice"},
    )
    balance = RateDAG(
        (
            state("X", domain="nonnegative", unit="1"),
            state("Z", domain="nonnegative", unit="1/s"),
            parameter("gamma", domain="positive", unit="1/s"),
            parameter("beta", domain="nonnegative", unit="1/s"),
            mul("gamma_x", "gamma", "X", unit="1/s"),
            add("offset", "gamma_x", "beta", unit="1/s"),
            sub("g", "Z", "offset", unit="1/s"),
        ),
        "g",
        metadata={"formula": "z-gamma*x-beta"},
    )
    model = ModelSpec(
        blocks=(ModelBlock("linear_dae", variables=("X", "Z"), contributions=("net_production",), constraints=("algebraic",)),),
        entities=(EntitySpec("system", "synthetic_system"),),
        variables=(
            VariableSpec("X", "system", "state", "linear_dae", (), (), "1", "nonnegative_real"),
            VariableSpec("Z", "system", "algebraic", "linear_dae", (), (), "1/s", "nonnegative_real"),
        ),
        parameters=(
            ParameterSpec("k", "1/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("gamma", "1/s", "positive", bounds=(0.0, None)),
            ParameterSpec("beta", "1/s", "nonnegative", bounds=(0.0, None)),
        ),
        channels=(ReactionSpec("net_production", {}, {"X": 1}, rate),),
        constraints=(algebraic_balance("algebraic", {"Z": balance}, hardness="HARD"),),
        state_order=("X",),
        channel_order=("net_production",),
        provenance=({"source": "synthetic analytical DAE", "version": "1.0.0"},),
    )
    z0 = gamma * x0 + beta
    return bind_problem(
        model,
        {"k": k, "gamma": gamma, "beta": beta},
        DAEInitial(x0={"X": x0}, z0={"Z": z0}),
        time_span,
        {},
        {},
        {"data_role": "analytical_demonstration", "is_experimental_data": False},
        (),
        (),
        output_grid,
    )


def brusselator_problem(
    *,
    A: float = 1.0,
    B: float = 2.8,
    x0: float = 1.0,
    y0: float = 1.0,
    time_span: tuple[float, float] = (0.0, 40.0),
    output_grid: Sequence[float] | None = None,
) -> ProblemSpec:
    """Declare the standard two-variable Brusselator reaction network.

    ``X'=A-(B+1)X+X^2Y`` and ``Y'=BX-X^2Y``.  The default B exceeds the
    equilibrium's Hopf threshold ``1+A^2``; this does not by itself prove a
    global periodic orbit or its uniqueness.
    """

    if output_grid is None:
        output_grid = tuple(time_span[0] + i * (time_span[1] - time_span[0]) / 1600 for i in range(1601))
    autocatalysis = mass_action(
        "autocatalytic_rate", {"X": 2, "Y": 1}, "k3",
        form="power_law", continuous_extension="power_law",
    )
    model = ModelSpec(
        blocks=(ModelBlock("brusselator", variables=("X", "Y"), contributions=("source", "decay", "conversion", "autocatalysis")),),
        entities=(EntitySpec("reactor", "well_mixed_reactor"),),
        variables=(
            VariableSpec("X", "reactor", "state", "brusselator", (), (), "1", "nonnegative_real"),
            VariableSpec("Y", "reactor", "state", "brusselator", (), (), "1", "nonnegative_real"),
        ),
        parameters=(
            ParameterSpec("A", "1/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("B", "1/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("unit_decay", "1/s", "positive", bounds=(0.0, None)),
            ParameterSpec("k3", "1/s", "nonnegative", bounds=(0.0, None)),
        ),
        channels=(
            ReactionSpec("source", {}, {"X": 1}, mass_action("source_rate", {}, "A")),
            ReactionSpec("decay", {"X": 1}, {}, mass_action("decay_rate", {"X": 1}, "unit_decay", form="power_law")),
            ReactionSpec("conversion", {"X": 1}, {"Y": 1}, mass_action("conversion_rate", {"X": 1}, "B", form="power_law")),
            ReactionSpec("autocatalysis", {"X": 2, "Y": 1}, {"X": 3}, autocatalysis),
        ),
        state_order=("X", "Y"),
        channel_order=("source", "decay", "conversion", "autocatalysis"),
        provenance=({"source": "synthetic Brusselator reference equations", "version": "1.0.0"},),
    )
    return bind_problem(
        model,
        {"A": A, "B": B, "unit_decay": 1.0, "k3": 1.0},
        StateInitial({"X": x0, "Y": y0}),
        time_span,
        {},
        {},
        {"data_role": "analytical_demonstration", "is_experimental_data": False},
        (),
        (),
        output_grid,
    )


def delayed_hematopoietic_feedback_problem(
    *,
    beta: float = 2.0,
    gamma: float = 1.0,
    K: float = 1.0,
    n: float = 10.0,
    tau: float = 2.0,
    history_value: float = 0.5,
    time_span: tuple[float, float] = (0.0, 40.0),
    output_grid: Sequence[float] | None = None,
) -> ProblemSpec:
    """Declare a scalar delayed negative-feedback cell-population caricature.

    ``X'=beta/(1+(X(t-tau)/K)^n)-gamma*X`` uses fixed constant history.  It is
    a mathematical negative-feedback example, not a calibrated hematopoiesis
    model or evidence of a clinical oscillation.
    """

    if output_grid is None:
        output_grid = tuple(time_span[0] + i * (time_span[1] - time_span[0]) / 1600 for i in range(1601))
    production = RateDAG(
        (
            state("X", domain="nonnegative", unit="1"),
            hill_repress_node("negative_feedback", "X", K="K", n="n", V=1.0, unit="1"),
            parameter("beta", domain="nonnegative", unit="1/s"),
            mul("production_rate", "beta", "negative_feedback", unit="1/s"),
        ),
        "production_rate",
    )
    model = ModelSpec(
        blocks=(ModelBlock("delayed_feedback", variables=("X",), contributions=("production", "loss")),),
        entities=(EntitySpec("population", "synthetic_cell_population"),),
        variables=(VariableSpec("X", "population", "state", "delayed_feedback", (), (), "1", "nonnegative_real"),),
        parameters=(
            ParameterSpec("beta", "1/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("gamma", "1/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("K", "1", "positive", bounds=(0.0, None)),
            ParameterSpec("n", "1", "positive", bounds=(0.0, None)),
        ),
        channels=(
            ReactionSpec("production", {}, {"X": 1}, production, delay=tau),
            ReactionSpec("loss", {"X": 1}, {}, mass_action("loss_rate", {"X": 1}, "gamma", form="power_law")),
        ),
        state_order=("X",),
        channel_order=("production", "loss"),
        provenance=({"source": "synthetic delayed negative feedback", "version": "1.0.0"},),
    )
    t0 = float(time_span[0])
    initial = HistoryInitial(
        phi={"kind": "constant", "start": t0 - tau, "end": t0, "values": {"X": history_value}},
        event_memory0={},
    )
    return bind_problem(
        model,
        {"beta": beta, "gamma": gamma, "K": K, "n": n},
        initial,
        time_span,
        {},
        {},
        {"data_role": "analytical_demonstration", "is_experimental_data": False, "calibrated": False},
        (),
        (),
        output_grid,
    )


__all__ = [
    "brusselator_problem",
    "delayed_hematopoietic_feedback_problem",
    "linear_dae_problem",
]
