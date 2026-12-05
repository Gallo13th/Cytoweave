"""Versioned linear and graph-spectral physical decoders.

Latent coordinates are not physical time or physical state until a decoder is
explicitly supplied.  For an affine decoder ``x = J z + c``, tangent vectors
map as ``J z_dot`` and covariance as ``J Sigma J.T``.  No nonlinear dynamics or
physical-time calibration is inferred from graph distances.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import FrozenMap, contract_error


def _readonly(values: Any, dtype: Any = np.float64) -> np.ndarray:
    array = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class LinearDecoder:
    """An affine physical decoder with explicit axes, version and units."""

    decoder_id: str
    version: str
    matrix: np.ndarray
    offset: Any
    physical_axis: tuple[str, ...]
    latent_axis: tuple[str, ...]
    physical_units: tuple[str, ...]
    latent_units: tuple[str, ...]
    metadata: FrozenMap | dict[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "matrix", _readonly(self.matrix))
        object.__setattr__(self, "offset", _readonly(self.offset))
        object.__setattr__(self, "physical_axis", tuple(self.physical_axis))
        object.__setattr__(self, "latent_axis", tuple(self.latent_axis))
        object.__setattr__(self, "physical_units", tuple(self.physical_units))
        object.__setattr__(self, "latent_units", tuple(self.latent_units))
        object.__setattr__(self, "metadata", FrozenMap(self.metadata or {}))
        if not self.decoder_id or not self.version:
            raise contract_error("E-SCHEMA-001", "/decoder", "non-empty decoder ID and version", {"id": self.decoder_id, "version": self.version}, stage="model")
        shape = (len(self.physical_axis), len(self.latent_axis))
        if self.matrix.shape != shape or self.offset.shape != (len(self.physical_axis),):
            raise contract_error("E-SCHEMA-001", "/decoder/matrix", f"matrix {shape} and physical offset", {"matrix": self.matrix.shape, "offset": self.offset.shape}, stage="model")
        if not np.all(np.isfinite(self.matrix)) or not np.all(np.isfinite(self.offset)):
            raise contract_error("E-NUM-001", "/decoder", "finite matrix and offset", None, stage="model")
        if len(self.physical_units) != len(self.physical_axis) or len(self.latent_units) != len(self.latent_axis):
            raise contract_error("E-UNIT-001", "/decoder/units", "one unit per physical and latent coordinate", None, stage="model")

    def decode(self, latent: Any) -> np.ndarray:
        values = np.asarray(latent, dtype=float)
        if values.ndim == 0 or values.shape[-1] != len(self.latent_axis) or not np.all(np.isfinite(values)):
            raise contract_error("E-SCHEMA-001", "/latent", f"a finite final latent axis of length {len(self.latent_axis)}", values.shape, stage="run")
        result = _readonly(values @ self.matrix.T + self.offset)
        return result

    def jacobian(self) -> np.ndarray:
        return self.matrix

    def project_tangent(self, latent_tangent: Any) -> np.ndarray:
        values = np.asarray(latent_tangent, dtype=float)
        if values.ndim == 0 or values.shape[-1] != len(self.latent_axis) or not np.all(np.isfinite(values)):
            raise contract_error("E-SCHEMA-001", "/latent_tangent", f"a finite final latent axis of length {len(self.latent_axis)}", values.shape, stage="run")
        return _readonly(values @ self.matrix.T)

    def transform_covariance(self, latent_covariance: Any) -> np.ndarray:
        covariance = np.asarray(latent_covariance, dtype=float)
        expected = (len(self.latent_axis), len(self.latent_axis))
        if covariance.shape != expected or not np.all(np.isfinite(covariance)):
            raise contract_error("E-SCHEMA-001", "/latent_covariance", f"a finite covariance with shape {expected}", covariance.shape, stage="run")
        if not np.allclose(covariance, covariance.T, rtol=0.0, atol=1e-12):
            raise contract_error("E-NUM-001", "/latent_covariance", "a symmetric covariance matrix", covariance, stage="run")
        return _readonly(self.matrix @ covariance @ self.matrix.T)

    def physical_drift(self, latent_drift: Any) -> np.ndarray:
        """Map a latent tangent only through this explicit affine decoder."""

        return self.project_tangent(latent_drift)


def graph_spectral_decoder(
    adjacency: Any,
    *,
    node_axis: Sequence[str],
    latent_axis: Sequence[str],
    decoder_id: str,
    version: str,
) -> LinearDecoder:
    """Construct a decoder from the smallest normalized-Laplacian eigenvectors.

    This is a graph representation map, not evidence that graph distance is a
    physical time or that latent coordinates obey a physical FPE.
    """

    matrix = np.asarray(adjacency, dtype=float)
    n = len(tuple(node_axis))
    latent = tuple(latent_axis)
    if matrix.shape != (n, n) or not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise contract_error("E-SCHEMA-001", "/adjacency", f"a finite nonnegative {(n,n)} adjacency", matrix.shape, stage="model")
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-12):
        raise contract_error("E-SCHEMA-001", "/adjacency", "a symmetric undirected adjacency", matrix, stage="model")
    degree = np.sum(matrix, axis=1)
    if np.any(degree <= 0) or not 1 <= len(latent) <= n:
        raise contract_error("E-CAP-001", "/graph", "positive node degrees and 1..n latent coordinates", {"degree": degree, "latent": len(latent)}, stage="model")
    inv_sqrt = 1.0 / np.sqrt(degree)
    laplacian = np.eye(n) - (matrix * inv_sqrt[:, None] * inv_sqrt[None, :])
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    selected = eigenvectors[:, :len(latent)]
    return LinearDecoder(
        decoder_id, version, selected, np.zeros(n), tuple(node_axis), latent,
        ("1",) * n, ("1",) * len(latent),
        {
            "kind": "graph_spectral_normalized_laplacian",
            "eigenvalues": tuple(float(item) for item in eigenvalues[:len(latent)]),
            "physical_time_calibrated": False,
            "scope": "representation only unless independent physical dynamics and time calibration are supplied",
        },
    )


def decode_latent(decoder: LinearDecoder, latent: Any) -> np.ndarray:
    if not isinstance(decoder, LinearDecoder):
        raise contract_error("E-LATENT-001", "/decoder", "a registered LinearDecoder before physical-state claims", type(decoder).__name__, stage="run")
    return decoder.decode(latent)


def decoder_jacobian(decoder: LinearDecoder) -> np.ndarray:
    if not isinstance(decoder, LinearDecoder):
        raise contract_error("E-LATENT-001", "/decoder", "a registered LinearDecoder before tangent claims", type(decoder).__name__, stage="run")
    return decoder.jacobian()


def project_tangent(decoder: LinearDecoder, latent_tangent: Any) -> np.ndarray:
    if not isinstance(decoder, LinearDecoder):
        raise contract_error("E-LATENT-001", "/decoder", "a registered LinearDecoder before dynamics claims", type(decoder).__name__, stage="run")
    return decoder.project_tangent(latent_tangent)


def transform_covariance(decoder: LinearDecoder, latent_covariance: Any) -> np.ndarray:
    if not isinstance(decoder, LinearDecoder):
        raise contract_error("E-LATENT-001", "/decoder", "a registered LinearDecoder before covariance claims", type(decoder).__name__, stage="run")
    return decoder.transform_covariance(latent_covariance)


__all__ = [
    "LinearDecoder", "decode_latent", "decoder_jacobian", "graph_spectral_decoder",
    "project_tangent", "transform_covariance",
]
