"""Declaration-only AIVC examples; no simulator or experimental data is implied."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .lifecycle import bind_problem
from .rates import (
    RateDAG, add, constant, div, hill_repress_node, mass_action, mul,
    parameter, pow, state,
)
from .specs import (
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


_DESIGN_PROVENANCE = ({"source": "AIVC design v1.0", "section": "7"},)


def _parameter_specs() -> tuple[ParameterSpec, ...]:
    return (
        ParameterSpec("km", "1/s", "nonnegative", bounds=(0.0, None)),
        ParameterSpec("K", "molecule", "positive", bounds=(0.0, None)),
        ParameterSpec("n", "1", "positive", bounds=(0.0, None)),
        ParameterSpec("gamma_m", "1/s", "nonnegative", bounds=(0.0, None)),
        ParameterSpec("kp", "1/s", "nonnegative", bounds=(0.0, None)),
        ParameterSpec("gamma_p", "1/s", "nonnegative", bounds=(0.0, None)),
    )


def _transcription_rate() -> RateDAG:
    """Return ``km * H_-(P; K, n, V=1)`` as pure data.

    The declared convention fixes the Hill amplitude ``V`` to dimensionless one,
    so the outer ``km`` supplies the propensity unit exactly once.  Equivalently,
    callers constructing their own DAG may use ``V=km`` without an outer factor.
    """

    nodes = (
        state("P", domain="count", unit="molecule"),
        hill_repress_node("repression", "P", K="K", n="n", V=1.0, unit="1"),
        parameter("km", domain="nonnegative", unit="1/s"),
        mul("a1", "km", "repression", unit="1/s"),
    )
    return RateDAG(
        nodes,
        "a1",
        metadata={
            "formula": "a1 = km * hill_repress(P; K, n, V=1)",
            "state_semantics": "P is a molecule count",
            "amplitude_convention": "V=1; km is applied once",
        },
    )


def self_repressing_gene_model() -> ModelSpec:
    """Declare the two-state, four-channel self-repressing gene model of §7."""

    block_id = "self_repressing_gene"
    variables = (
        VariableSpec(
            "M", "M", "state", block_id, (), (), "molecule", "nonnegative_integer",
        ),
        VariableSpec(
            "P", "P", "state", block_id, (), (), "molecule", "nonnegative_integer",
        ),
    )
    channels = (
        ReactionSpec(
            "R1", {}, {"M": 1}, _transcription_rate(),
            evidence="regulated transcription", provenance=_DESIGN_PROVENANCE,
        ),
        ReactionSpec(
            "R2", {"M": 1}, {}, mass_action("a2", {"M": 1}, "gamma_m"),
            evidence="mRNA degradation", provenance=_DESIGN_PROVENANCE,
        ),
        ReactionSpec(
            "R3", {}, {"P": 1}, mass_action("a3", {"M": 1}, "kp"),
            evidence="translation", provenance=_DESIGN_PROVENANCE,
        ),
        ReactionSpec(
            "R4", {"P": 1}, {}, mass_action("a4", {"P": 1}, "gamma_p"),
            evidence="protein degradation", provenance=_DESIGN_PROVENANCE,
        ),
    )
    return ModelSpec(
        blocks=(ModelBlock(
            block_id,
            variables=("M", "P"),
            contributions=("R1", "R2", "R3", "R4"),
            provenance=_DESIGN_PROVENANCE,
        ),),
        entities=(
            EntitySpec("M", "mRNA", name="mRNA molecule count", provenance=_DESIGN_PROVENANCE),
            EntitySpec("P", "protein", name="protein molecule count", provenance=_DESIGN_PROVENANCE),
        ),
        variables=variables,
        parameters=_parameter_specs(),
        channels=channels,
        provenance=_DESIGN_PROVENANCE,
        state_order=("M", "P"),
        channel_order=("R1", "R2", "R3", "R4"),
    )


def self_repressing_gene_problem(
    parameter_bindings: Mapping[str, Any] | None = None,
    *,
    initial: StateInitial | Mapping[str, int] | Sequence[int] | None = None,
    time_span: tuple[float, float] = (0.0, 10.0),
    boundary: Any = None,
    inputs: Any = None,
    context: Mapping[str, Any] | None = None,
    scheduled_events: Sequence[Any] = (),
    approximations: Sequence[Any] = (),
    output_grid: Sequence[float] | None = None,
    model: ModelSpec | None = None,
    **parameter_overrides: Any,
) -> ProblemSpec:
    """Bind a demonstration problem with synthetic defaults, not observations.

    Parameter overrides use declaration IDs, for example ``km=4.0, n=2.0``.
    The default context permanently records the demonstration-only data role;
    callers supplying context must explicitly preserve that declaration.
    """

    values: dict[str, Any] = {
        "km": 10.0,
        "K": 20.0,
        "n": 2.0,
        "gamma_m": 1.0,
        "kp": 1.0,
        "gamma_p": 0.1,
    }
    if parameter_bindings is not None:
        values.update(parameter_bindings)
    values.update(parameter_overrides)
    if initial is None:
        initial = StateInitial({"M": 0, "P": 0})
    elif not isinstance(initial, StateInitial):
        initial = StateInitial(initial)
    if output_grid is None:
        output_grid = tuple(float(index) / 10.0 for index in range(101))
    demonstration = {
        "data_role": "demonstration_only",
        "is_experimental_data": False,
        "description": "Synthetic default bindings for declaration and reaction-math demonstrations only.",
    }
    if context:
        demonstration.update(context)
    return bind_problem(
        model or self_repressing_gene_model(),
        values,
        initial,
        time_span,
        {} if boundary is None else boundary,
        {} if inputs is None else inputs,
        demonstration,
        scheduled_events,
        approximations,
        output_grid,
    )


def birth_death_model() -> ModelSpec:
    """A minimal exact-count birth/death declaration used by contract tests."""

    block_id = "birth_death"
    return ModelSpec(
        blocks=(ModelBlock(block_id, variables=("X",), contributions=("birth", "death")),),
        entities=(EntitySpec("X", "species"),),
        variables=(VariableSpec(
            "X", "X", "state", block_id, (), (), "molecule", "nonnegative_integer",
        ),),
        parameters=(
            ParameterSpec("k_birth", "1/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("k_death", "1/s", "nonnegative", bounds=(0.0, None)),
        ),
        channels=(
            ReactionSpec("birth", {}, {"X": 1}, mass_action("a_birth", {}, "k_birth")),
            ReactionSpec("death", {"X": 1}, {}, mass_action("a_death", {"X": 1}, "k_death")),
        ),
        state_order=("X",),
        channel_order=("birth", "death"),
    )


def birth_death_problem(
    *,
    k_birth: float = 2.0,
    k_death: float = 0.5,
    x0: int = 1,
    time_span: tuple[float, float] = (0.0, 1.0),
    output_grid: Sequence[float] = (0.0, 0.5, 1.0),
) -> ProblemSpec:
    return bind_problem(
        birth_death_model(),
        {"k_birth": k_birth, "k_death": k_death},
        StateInitial({"X": x0}),
        time_span,
        {},
        {},
        {"data_role": "demonstration_only", "is_experimental_data": False},
        (),
        (),
        output_grid,
    )


def delayed_decay_problem(
    *,
    gamma: float = 0.25,
    tau: float = 0.5,
    x0: float = 4.0,
    time_span: tuple[float, float] = (0.0, 1.0),
    output_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> ProblemSpec:
    """Declare ``X'=-gamma*X(t-tau)`` with a constant history function."""

    model = ModelSpec(
        blocks=(ModelBlock("delayed_decay", variables=("X",), contributions=("death",)),),
        entities=(EntitySpec("X", "species"),),
        variables=(VariableSpec(
            "X", "X", "state", "delayed_decay", (), (), "molecule", "nonnegative_integer",
        ),),
        parameters=(ParameterSpec("gamma", "1/s", "nonnegative", bounds=(0.0, None)),),
        channels=(ReactionSpec(
            "death", {"X": 1}, {}, mass_action("a_death", {"X": 1}, "gamma"), delay=tau,
            evidence="fixed delay in the rate argument; not a completion-delay queue",
        ),),
        state_order=("X",), channel_order=("death",),
    )
    t0 = float(time_span[0])
    initial = HistoryInitial(
        phi={"kind": "constant", "start": t0 - tau, "end": t0, "values": {"X": x0}},
        event_memory0={},
    )
    return bind_problem(
        model, {"gamma": gamma}, initial, time_span, {}, {},
        {"data_role": "analytical_demonstration", "is_experimental_data": False},
        (), (), output_grid,
    )


def positive_feedback_model() -> ModelSpec:
    """Declare ``X'=alpha*(1+X^2)/(rho+X^2)-k*X`` using one RateDAG."""

    production = RateDAG(
        (
            state("X", domain="count", unit="molecule"),
            constant("one", 1.0),
            pow("square", "X", 2.0),
            add("numerator", "one", "square"),
            parameter("rho", domain="positive"),
            add("denominator", "rho", "square"),
            div("fraction", "numerator", "denominator"),
            parameter("alpha", domain="nonnegative", unit="1/s"),
            mul("production_rate", "alpha", "fraction", unit="1/s"),
        ),
        "production_rate",
        metadata={"formula": "alpha * (1 + X^2) / (rho + X^2)"},
    )
    return ModelSpec(
        blocks=(ModelBlock("positive_feedback", variables=("X",), contributions=("production", "death")),),
        entities=(EntitySpec("X", "species"),),
        variables=(VariableSpec(
            "X", "X", "state", "positive_feedback", (), (), "molecule", "nonnegative_integer",
        ),),
        parameters=(
            ParameterSpec("alpha", "1/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("rho", "1", "positive", bounds=(0.0, None)),
            ParameterSpec("k", "1/s", "nonnegative", bounds=(0.0, None)),
        ),
        channels=(
            ReactionSpec("production", {}, {"X": 1}, production),
            ReactionSpec("death", {"X": 1}, {}, mass_action("death_rate", {"X": 1}, "k")),
        ),
        state_order=("X",), channel_order=("production", "death"),
    )


def positive_feedback_problem(
    *,
    alpha: float = 10.0,
    rho: float = 20.0,
    k: float = 1.0,
    x0: float = 1.0,
    time_span: tuple[float, float] = (0.0, 30.0),
    output_grid: Sequence[float] | None = None,
) -> ProblemSpec:
    """Bind a synthetic positive-feedback example with three nonnegative roots."""

    if output_grid is None:
        output_grid = tuple(time_span[0] + index * (time_span[1] - time_span[0]) / 300 for index in range(301))
    return bind_problem(
        positive_feedback_model(), {"alpha": alpha, "rho": rho, "k": k},
        StateInitial({"X": x0}), time_span, {}, {},
        {"data_role": "analytical_demonstration", "is_experimental_data": False},
        (), (), output_grid,
    )


__all__ = [
    "birth_death_model", "birth_death_problem", "delayed_decay_problem",
    "positive_feedback_model", "positive_feedback_problem",
    "self_repressing_gene_model", "self_repressing_gene_problem",
]
