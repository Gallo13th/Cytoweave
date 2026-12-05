"""Explicit one-dimensional Fokker--Planck residual evaluation.

This is a residual evaluator for supplied low-dimensional fields, not a direct
high-dimensional density solver.  Drift and unit-time diffusion covariance are
separate inputs, and the FPE diffusion term carries the required factor 1/2.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def _get(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _array(result: Any, name: str, shape: tuple[int, ...], *, required: bool = True) -> np.ndarray | None:
    value = _get(result, name)
    if value is None:
        if required:
            raise ValueError(f"missing explicit {name} with shape {shape}")
        return None
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite with exact shape {shape}, got {array.shape}")
    return array


def fpe_residual_1d(result: Any, *, probability: bool) -> np.ndarray:
    """Evaluate a supplied 1-D FPE residual without inferring time derivatives.

    Required arrays have exact ``[time, space]`` axes: density, physical time
    derivative, drift, unit-time diffusion covariance, local source rate and
    nonlocal density-rate contribution.  Probability residuals additionally
    require either an explicitly conservative mode or a declared net-growth
    removal term.  Missing snapshot derivatives therefore remain untestable.
    """

    density_raw = _get(result, "density", _get(result, "number_density"))
    grid_raw = _get(result, "grid", _get(result, "support"))
    if density_raw is None or grid_raw is None:
        raise ValueError("density and one-dimensional support/grid are required")
    density = np.asarray(density_raw, dtype=float)
    grid = np.asarray(grid_raw, dtype=float)
    if density.ndim != 2 or grid.shape != (density.shape[1],) or len(grid) < 3:
        raise ValueError("density [time,space] and matching 1-D grid with at least three points are required")
    if not np.all(np.isfinite(density)) or np.any(density < 0) or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
        raise ValueError("finite nonnegative density and strictly increasing finite grid are required")
    shape = density.shape
    derivative = _array(result, "time_derivatives", shape)
    drift = _array(result, "drift", shape)
    diffusion = _array(result, "diffusion", shape)
    source = _array(result, "source_rate", shape)
    nonlocal_rate = _array(result, "nonlocal_rate", shape)
    assert derivative is not None and drift is not None and diffusion is not None and source is not None and nonlocal_rate is not None
    if np.any(diffusion < 0):
        raise ValueError("unit-time diffusion covariance must be nonnegative")
    expected_measure = "probability_density" if probability else "number_density"
    measure = _get(result, "measure")
    if measure != expected_measure:
        raise ValueError(f"measure must be {expected_measure}, not {measure!r}")

    diffusion_density_derivative = np.gradient(diffusion * density, grid, axis=1, edge_order=2)
    flux = drift * density - 0.5 * diffusion_density_derivative
    conservative = -np.gradient(flux, grid, axis=1, edge_order=2)
    evolution = conservative + source * density + nonlocal_rate
    if probability:
        mode = _get(result, "probability_mode")
        if mode == "conservative":
            if np.any(source != 0) or np.any(nonlocal_rate != 0):
                raise ValueError("conservative probability FPE requires explicit zero source and nonlocal rates")
        elif mode == "normalized_net_growth_removed":
            growth = _array(result, "net_growth_rate", (shape[0],))
            assert growth is not None
            evolution = evolution - growth[:, None] * density
        else:
            raise ValueError("probability_mode must be conservative or normalized_net_growth_removed")
    residual = derivative - evolution
    if not np.all(np.isfinite(residual)):
        raise ValueError("non-finite FPE residual")
    return residual


__all__ = ["fpe_residual_1d"]
