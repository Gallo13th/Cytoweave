"""Discrete weighted population source and division operators.

Number densities and normalised probability densities are distinct objects.
The division convention includes parent loss and a daughter-integral source;
it is not assumed to conserve number density.  Adjointness is defined by the
supplied quadrature weights and checked by a discrete weighted pairing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import FrozenMap, contract_error, freeze_value


def _readonly(values: Any, dtype: Any = np.float64) -> np.ndarray:
    array = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class PopulationKernel:
    """A division kernel on an explicit support and quadrature measure.

    ``division_kernel[i,j]`` is the daughter density at child index ``j`` per
    division of parent ``i``.  Its weighted child integral is the expected
    daughter count and need not equal one.  The generator contains ``-b_i n_i``
    for parent loss, ``-d_i n_i`` for death, a weighted daughter source, and an
    optional signed local net source.
    """

    support: np.ndarray
    integration_weights: np.ndarray
    birth_rate: np.ndarray
    death_rate: np.ndarray
    division_kernel: np.ndarray
    local_net_source: Any = 0.0
    measure: str = "number_density"
    convention: str = "parent_loss_plus_weighted_daughter_source"
    metadata: FrozenMap | dict[str, Any] | None = None

    def __post_init__(self) -> None:
        for name in ("support", "integration_weights", "birth_rate", "death_rate", "division_kernel", "local_net_source"):
            object.__setattr__(self, name, _readonly(getattr(self, name)))
        object.__setattr__(self, "metadata", FrozenMap(self.metadata or {}))
        n = len(self.support)
        if n == 0 or self.support.ndim != 1 or not np.all(np.isfinite(self.support)):
            raise contract_error("E-SCHEMA-001", "/support", "a non-empty finite one-dimensional support", self.support, stage="model")
        for name in ("integration_weights", "birth_rate", "death_rate"):
            array = getattr(self, name)
            if array.shape != (n,) or not np.all(np.isfinite(array)):
                raise contract_error("E-SCHEMA-001", "/" + name, f"finite shape {(n,)}", array.shape, stage="model")
        if np.any(self.integration_weights <= 0) or np.any(self.birth_rate < 0) or np.any(self.death_rate < 0):
            raise contract_error("E-NUM-001", "/population_kernel", "positive weights and nonnegative birth/death rates", None, stage="model")
        if self.division_kernel.shape != (n, n) or not np.all(np.isfinite(self.division_kernel)) or np.any(self.division_kernel < 0):
            raise contract_error("E-SCHEMA-001", "/division_kernel", f"a finite nonnegative {(n,n)} kernel", self.division_kernel.shape, stage="model")
        if self.local_net_source.shape not in {(), (n,)} or not np.all(np.isfinite(self.local_net_source)):
            raise contract_error("E-SCHEMA-001", "/local_net_source", "a finite scalar or support vector", self.local_net_source.shape, stage="model")
        if self.measure != "number_density" or self.convention != "parent_loss_plus_weighted_daughter_source":
            raise contract_error("E-CAP-001", "/population_semantics", "explicit number density with parent-loss division convention", {"measure": self.measure, "convention": self.convention}, stage="model")

    @property
    def daughters_per_division(self) -> np.ndarray:
        result = _readonly(self.division_kernel @ self.integration_weights)
        return result


@dataclass(frozen=True)
class PopulationDensity:
    """A density or density-rate with an explicit, non-interchangeable measure."""

    values: np.ndarray
    support: np.ndarray
    integration_weights: np.ndarray
    measure: str
    metadata: FrozenMap | dict[str, Any] | None = None

    def __post_init__(self) -> None:
        for name in ("values", "support", "integration_weights"):
            object.__setattr__(self, name, _readonly(getattr(self, name)))
        object.__setattr__(self, "metadata", FrozenMap(self.metadata or {}))
        if self.values.shape != self.support.shape or self.integration_weights.shape != self.support.shape:
            raise contract_error("E-SCHEMA-001", "/density", "matching value, support and weight axes", {"values": self.values.shape, "support": self.support.shape, "weights": self.integration_weights.shape}, stage="run")
        if self.measure not in {"number_density", "number_density_rate", "probability_density"}:
            raise contract_error("E-CAP-001", "/measure", "number density, number-density rate, or probability density", self.measure, stage="run")

    @property
    def mass(self) -> float:
        return float(self.integration_weights @ self.values)


def _vector(values: Any, kernel: PopulationKernel, path: str, *, nonnegative: bool) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != kernel.support.shape or not np.all(np.isfinite(array)) or (nonnegative and np.any(array < 0)):
        raise contract_error("E-SCHEMA-001", path, f"finite {'nonnegative ' if nonnegative else ''}shape {kernel.support.shape}", array.shape, stage="run")
    return array


def nonlocal_generator_apply(distribution: Any, kernel: PopulationKernel) -> PopulationDensity:
    """Return ``-(b+d)n + (w*b*n) @ K + s*n`` as a number-density rate.

    The daughter source weights the **parent** nodes: the child source at index
    ``j`` is ``sum_i w_i b_i n_i K[i, j]``, so its weighted mass equals
    ``sum_i w_i b_i n_i * daughters_per_division[i]``.  Weighting the child axis
    instead would break the discrete weighted adjoint identity on a non-uniform
    grid.
    """

    if not isinstance(kernel, PopulationKernel):
        raise contract_error("E-SCHEMA-001", "/kernel", "PopulationKernel", type(kernel).__name__, stage="run")
    n = _vector(distribution.values if isinstance(distribution, PopulationDensity) else distribution, kernel, "/distribution", nonnegative=True)
    weighted_daughters = (kernel.integration_weights * kernel.birth_rate * n) @ kernel.division_kernel
    rate = -(kernel.birth_rate + kernel.death_rate) * n + weighted_daughters + kernel.local_net_source * n
    return PopulationDensity(
        rate, kernel.support, kernel.integration_weights, "number_density_rate",
        {"convention": kernel.convention, "source": "nonlocal_generator_apply"},
    )


def nonlocal_adjoint_apply(test_function: Any, kernel: PopulationKernel) -> np.ndarray:
    """Return the weighted L2 adjoint applied to an arbitrary test function."""

    if not isinstance(kernel, PopulationKernel):
        raise contract_error("E-SCHEMA-001", "/kernel", "PopulationKernel", type(kernel).__name__, stage="run")
    phi = _vector(test_function, kernel, "/test_function", nonnegative=False)
    daughter_test = np.sum(kernel.division_kernel * kernel.integration_weights[None, :] * phi[None, :], axis=1)
    result = kernel.birth_rate * (daughter_test - phi) - kernel.death_rate * phi + kernel.local_net_source * phi
    result = _readonly(result)
    return result


def weighted_adjoint_pairing(distribution: Any, test_function: Any, kernel: PopulationKernel) -> float:
    """Return ``<phi,Ln>_w-<L*phi,n>_w``; zero is the acceptance criterion."""

    n = _vector(distribution.values if isinstance(distribution, PopulationDensity) else distribution, kernel, "/distribution", nonnegative=True)
    phi = _vector(test_function, kernel, "/test_function", nonnegative=False)
    forward = nonlocal_generator_apply(n, kernel).values
    adjoint = nonlocal_adjoint_apply(phi, kernel)
    return float(np.sum(kernel.integration_weights * phi * forward) - np.sum(kernel.integration_weights * n * adjoint))


def normalize_population_density(distribution: Any, kernel: PopulationKernel) -> PopulationDensity:
    """Normalise a positive-mass number density without changing its source record."""

    n = _vector(distribution.values if isinstance(distribution, PopulationDensity) else distribution, kernel, "/distribution", nonnegative=True)
    mass = float(kernel.integration_weights @ n)
    if not np.isfinite(mass) or mass <= 0:
        raise contract_error("E-NUM-001", "/distribution/mass", "a finite positive number-density mass", mass, stage="run")
    return PopulationDensity(
        n / mass, kernel.support, kernel.integration_weights, "probability_density",
        {"derived_from": "number_density", "original_mass": mass, "normalization": "explicit postprocessing, not source removal"},
    )


__all__ = [
    "PopulationDensity", "PopulationKernel", "nonlocal_adjoint_apply",
    "nonlocal_generator_apply", "normalize_population_density", "weighted_adjoint_pairing",
]
