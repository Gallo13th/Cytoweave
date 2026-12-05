"""Synthetic finite-volume reaction--diffusion declarations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .lifecycle import bind_problem
from .rates import mass_action
from .specs import (
    EntitySpec,
    FieldInitial,
    ModelBlock,
    ModelSpec,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    VariableSpec,
)


def diffusion_field_problem(
    *,
    diffusion: float = 0.05,
    n_space: int = 80,
    length: float = 1.0,
    time_span: tuple[float, float] = (0.0, 0.2),
    output_grid: Sequence[float] | None = None,
    boundary: Mapping[str, Any] | None = None,
    profile: str = "neumann_cosine",
) -> ProblemSpec:
    """Declare pure diffusion on uniform cell centres in ``[0,length]``.

    ``neumann_cosine`` uses zero-flux ends and
    ``u(x,0)=2+cos(pi*x/L)``.  ``dirichlet_sine`` uses zero Dirichlet
    ends and ``u(x,0)=sin(pi*x/L)``; ``periodic_sine`` uses a periodic sine.
    """

    if output_grid is None:
        output_grid = tuple(time_span[0] + i * (time_span[1] - time_span[0]) / 40 for i in range(41))
    dx = length / n_space
    x = (np.arange(n_space) + 0.5) * dx
    if boundary is None:
        if profile == "dirichlet_sine":
            boundary = {
                "left": {"kind": "dirichlet", "value": 0.0},
                "right": {"kind": "dirichlet", "value": 0.0},
            }
        elif profile == "periodic_sine":
            boundary = {"left": {"kind": "periodic"}, "right": {"kind": "periodic"}}
        else:
            boundary = {
                "left": {"kind": "neumann", "value": 0.0},
                "right": {"kind": "neumann", "value": 0.0},
            }
    if profile == "neumann_cosine":
        values = 2.0 + np.cos(np.pi * x / length)
    elif profile == "dirichlet_sine":
        values = np.sin(np.pi * x / length)
    elif profile == "periodic_sine":
        values = np.sin(2.0 * np.pi * x / length)
    else:
        raise ValueError("unknown analytical diffusion profile")
    model = ModelSpec(
        blocks=(ModelBlock("diffusion_field", variables=("U",), contributions=()),),
        entities=(EntitySpec("domain", "one_dimensional_spatial_domain"),),
        variables=(VariableSpec("U", "domain", "field", "diffusion_field", ("space",), (n_space,), "1", "real"),),
        channels=(),
        state_order=("U",),
        channel_order=(),
        provenance=({"source": "synthetic diffusion analytical reference", "version": "1.0.0"},),
    )
    boundary = dict(boundary)
    boundary["diffusion"] = {"U": diffusion}
    return bind_problem(
        model, {},
        FieldInitial(values={"U": values}, grid={"coordinates": x, "unit": "um"}),
        time_span, boundary, {},
        {"data_role": "analytical_demonstration", "is_experimental_data": False},
        (), (), output_grid,
    )


def reaction_diffusion_problem(
    *,
    diffusion: float = 0.02,
    production: float = 0.3,
    degradation: float = 0.4,
    n_space: int = 50,
    length: float = 1.0,
    time_span: tuple[float, float] = (0.0, 0.5),
    output_grid: Sequence[float] | None = None,
) -> ProblemSpec:
    """Declare ``U_t=k-gamma*U+D*U_xx`` with zero-flux boundaries."""

    if output_grid is None:
        output_grid = tuple(time_span[0] + i * (time_span[1] - time_span[0]) / 50 for i in range(51))
    dx = length / n_space
    x = (np.arange(n_space) + 0.5) * dx
    initial = 0.2 + 0.1 * np.cos(np.pi * x / length)
    model = ModelSpec(
        blocks=(ModelBlock("rd_field", variables=("U",), contributions=("production", "degradation")),),
        entities=(EntitySpec("domain", "one_dimensional_spatial_domain"),),
        variables=(VariableSpec("U", "domain", "field", "rd_field", ("space",), (n_space,), "1", "nonnegative_real"),),
        parameters=(
            ParameterSpec("k", "1/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("gamma", "1/s", "nonnegative", bounds=(0.0, None)),
        ),
        channels=(
            ReactionSpec("production", {}, {"U": 1}, mass_action("production_rate", {}, "k")),
            ReactionSpec("degradation", {"U": 1}, {}, mass_action("degradation_rate", {"U": 1}, "gamma", form="power_law")),
        ),
        state_order=("U",), channel_order=("production", "degradation"),
        provenance=({"source": "synthetic linear reaction-diffusion reference", "version": "1.0.0"},),
    )
    boundary = {
        "left": {"kind": "neumann", "value": 0.0},
        "right": {"kind": "neumann", "value": 0.0},
        "diffusion": {"U": diffusion},
    }
    return bind_problem(
        model, {"k": production, "gamma": degradation},
        FieldInitial(values={"U": initial}, grid={"coordinates": x, "unit": "um"}),
        time_span, boundary, {},
        {"data_role": "analytical_demonstration", "is_experimental_data": False},
        (), (), output_grid,
    )


import numpy as np  # kept below declarations to make the numerical construction explicit


__all__ = ["diffusion_field_problem", "reaction_diffusion_problem"]
