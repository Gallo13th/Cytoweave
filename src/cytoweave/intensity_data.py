"""Content-addressed NPZ ingestion for continuous intensity observations.

This module validates real proteomics and metabolomics intensity data against an
existing :class:`DataBinding`.  It never changes a model, problem, reaction
channel or kernel, and it never imputes, normalizes or batch-corrects a value.

Three rules are specific to intensities:

* observed values must be finite and strictly positive;
* a masked element must carry a reason, and a ``below_detection_limit`` mask is
  only accepted when the kernel declares that detection limit and the stored
  value is not a plausible above-limit intensity;
* an observed element may never fall below a declared detection limit.

Loading succeeds only when the observation binding is ready; ``simulation``,
``fit`` and ``identify`` remain disabled.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np

from .data import (
    DataReadinessReport,
    _DISABLED_CLAIMS,
    _array,
    _fail,
    _read_npz,
    _readonly,
    _text_scalar,
    _validate_claims,
    _validate_coordinates,
    _validate_design_and_coordinates,
    _validate_latent_decoder,
    _validate_time,
)
from .errors import ContractError, FrozenMap, ValidationReport
from .observation import DataBinding
from .specs import stable_digest
from .units import UnitParseError, compatible


INTENSITY_SEMANTICS = frozenset({"protein_intensity", "metabolite_relative_intensity"})
_CENSORING_REASON = "below_detection_limit"


@dataclass(frozen=True)
class IntensityDataset:
    """Read-only intensities with immutable alignment and provenance metadata."""

    observation_id: str
    values: np.ndarray
    axes: tuple[str, ...]
    unit: str
    semantics: str
    missing_mask: np.ndarray
    missing_reasons: tuple[str, ...]
    coordinates: Mapping[str, tuple[Any, ...]]
    state_refs: tuple[str, ...]
    dataset_ref: Mapping[str, Any]
    file_sha256: str
    time: Mapping[str, Any]
    design: Mapping[str, Any]
    model_summary: Mapping[str, Any]
    observation_spec_summary: Mapping[str, Any]
    kernel_summary: Mapping[str, Any]
    descriptive_statistics: Mapping[str, Any]
    readiness: DataReadinessReport

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", _readonly(self.values, np.float64))
        object.__setattr__(self, "missing_mask", _readonly(self.missing_mask, bool))
        object.__setattr__(self, "axes", tuple(self.axes))
        object.__setattr__(self, "state_refs", tuple(self.state_refs))
        object.__setattr__(self, "missing_reasons", tuple(self.missing_reasons))
        for name in (
            "coordinates", "dataset_ref", "time", "design", "model_summary",
            "observation_spec_summary", "kernel_summary", "descriptive_statistics",
        ):
            value = getattr(self, name)
            object.__setattr__(self, name, value if isinstance(value, FrozenMap) else FrozenMap(value))

    @property
    def mask(self) -> np.ndarray:
        return self.missing_mask

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape

    @property
    def n_valid(self) -> int:
        return int(self.descriptive_statistics["n_valid"])

    @property
    def n_missing(self) -> int:
        return int(self.descriptive_statistics["n_missing"])


def _descriptive_statistics(values: np.ndarray, missing: np.ndarray) -> FrozenMap:
    valid = values[~missing]
    n_valid = int(valid.size)
    return FrozenMap(
        {
            "n_valid": n_valid,
            "n_missing": int(np.count_nonzero(missing)),
            "mean": float(valid.mean()) if n_valid else None,
            "variance": float(valid.var()) if n_valid else None,
            "minimum": float(valid.min()) if n_valid else None,
            "maximum": float(valid.max()) if n_valid else None,
            "evidence_scope": "descriptive_only_not_dynamics_validation",
        }
    )


def _validate_intensities(
    arrays: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    raw = _array(arrays, "values")
    if np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(raw.dtype, np.floating):
        _fail(
            "E-OBS-001", "/values", "a floating-point intensity array",
            raw.dtype.str,
            remedy="Integer counts belong to the count route; intensities are continuous.",
        )
    values = np.asarray(raw, dtype=np.float64)

    missing = _array(arrays, "missing_mask")
    if not np.issubdtype(missing.dtype, np.bool_) or missing.shape != values.shape:
        _fail(
            "E-OBS-001", "/missing_mask",
            {"dtype": "bool", "shape": values.shape},
            {"dtype": missing.dtype.str, "shape": missing.shape},
        )

    raw_axes = _array(arrays, "axes")
    if raw_axes.ndim != 1 or raw_axes.dtype.kind != "U" or len(raw_axes) != values.ndim:
        _fail(
            "E-SCHEMA-001", "/axes",
            "a one-dimensional Unicode array with one axis per values dimension",
            {"shape": raw_axes.shape, "dtype": raw_axes.dtype.str, "values_ndim": values.ndim},
        )
    axes = tuple(str(item) for item in raw_axes.tolist())
    if any(not axis or axis.strip() != axis for axis in axes) or len(set(axes)) != len(axes):
        _fail("E-SCHEMA-001", "/axes", "unique, non-empty, trimmed axis names", axes)
    return _readonly(values, np.float64), _readonly(missing, bool), axes


def _validate_missing_reasons(
    arrays: Mapping[str, np.ndarray], missing: np.ndarray,
) -> tuple[str, ...]:
    if "missing_reason" not in arrays:
        if np.any(missing):
            _fail("E-SCHEMA-001", "/missing_reason", "a reason for every explicitly masked element", "missing")
        return ()
    raw = arrays["missing_reason"]
    if raw.dtype.kind != "U" or not (raw.ndim == 0 or raw.shape == missing.shape):
        _fail(
            "E-SCHEMA-001", "/missing_reason",
            "a scalar Unicode reason or a Unicode array with missing_mask shape",
            {"shape": raw.shape, "dtype": raw.dtype.str},
        )
    if raw.ndim == 0:
        reason = str(raw.item()).strip()
        if np.any(missing) and not reason:
            _fail("E-SCHEMA-001", "/missing_reason", "a non-empty reason for masked elements", reason)
        return (reason,) if reason and np.any(missing) else ()
    reasons = raw[missing]
    if reasons.size and any(not str(item).strip() for item in reasons.tolist()):
        _fail("E-SCHEMA-001", "/missing_reason", "a non-empty reason at every masked element", "empty reason")
    return tuple(dict.fromkeys(str(item).strip() for item in reasons.tolist()))


def _validate_observed_variables(binding: DataBinding, semantics: str) -> None:
    if semantics not in INTENSITY_SEMANTICS:
        _fail("E-OBS-001", "/semantics", f"one of {sorted(INTENSITY_SEMANTICS)}", semantics)
    for index, variable in enumerate(binding.observation_spec.observed_variables):
        if variable.get("data_type") not in {"float", "real"}:
            _fail("E-OBS-001", f"/observed_variables/{index}", "continuous float intensities", variable)
        if variable.get("semantics") != semantics:
            _fail(
                "E-REF-001", f"/observed_variables/{index}/semantics", semantics,
                variable.get("semantics"),
                remedy="The NPZ semantics and observation metadata must describe the same intensity variable.",
            )


def _validate_censoring(
    values: np.ndarray,
    missing: np.ndarray,
    reasons: tuple[str, ...],
    detection_limit: Any,
    reason_array: np.ndarray | None = None,
) -> None:
    """Reject imputations and below-limit observations that claim to be observed."""

    valid = ~missing
    if np.any(valid):
        observed = values[valid]
        if not np.all(np.isfinite(observed)):
            _fail("E-OBS-001", "/values", "finite intensities at every observed element", "NaN or infinity")
        if np.any(observed <= 0.0):
            _fail("E-OBS-001", "/values", "strictly positive observed intensities", "non-positive value")
        if detection_limit is not None and np.any(observed < float(detection_limit)):
            _fail(
                "E-OBS-001", "/values",
                f"observed intensities at or above the declared detection limit {detection_limit}",
                float(np.min(observed)),
                remedy="A below-limit measurement must be masked with reason below_detection_limit, never observed.",
            )
    if not np.any(missing):
        return

    if reason_array is not None and reason_array.shape == missing.shape:
        element_reasons = np.asarray(reason_array, dtype="U64")[missing]
    else:
        element_reasons = np.asarray(
            [reasons[0]] * int(np.count_nonzero(missing)) if reasons else [""], dtype="U64",
        )
        if not reasons:
            _fail("E-SCHEMA-001", "/missing_reason", "a reason for every masked element", "missing")

    censored = element_reasons == _CENSORING_REASON
    if np.any(censored) and detection_limit is None:
        _fail(
            "E-REF-001", "/missing_reason",
            "a kernel detection limit for below_detection_limit masks", tuple(sorted(set(element_reasons.tolist()))),
            remedy="Censoring must be declared by the observation kernel, not inferred from the data.",
        )
    masked_values = values[missing]
    retained = np.isfinite(masked_values) & (masked_values > 0.0)
    if np.any(retained & ~censored):
        _fail(
            "E-OBS-001", "/values", "NaN at masked elements that are not declared as censored",
            "imputed or retained value under a mask",
            remedy="Masked elements must not carry an imputed intensity.",
        )
    if np.any(retained & censored) and detection_limit is not None:
        censored_values = masked_values[retained & censored]
        if np.any(censored_values > float(detection_limit)):
            _fail(
                "E-OBS-001", "/values", "masked censored values at or below the declared detection limit",
                float(np.max(censored_values)),
            )


def load_intensity_data(binding: DataBinding, path: str | os.PathLike[str]) -> IntensityDataset:
    """Load and validate one intensity NPZ against an immutable data binding."""

    if not isinstance(binding, DataBinding):
        _fail("E-SCHEMA-001", "/binding", "observation.DataBinding", type(binding).__name__)
    source = Path(path)
    payload, arrays = _read_npz(source)
    digest = hashlib.sha256(payload).hexdigest()
    expected_digest = binding.dataset_ref["sha256"].lower()
    if digest != expected_digest:
        _fail("E-REF-001", "/dataset_ref/sha256", expected_digest, digest)

    values, missing, axes = _validate_intensities(arrays)
    unit = _text_scalar(_array(arrays, "unit"), "/unit")
    semantics = _text_scalar(_array(arrays, "semantics"), "/semantics")
    try:
        if not compatible(unit, binding.kernel.observed_unit):
            _fail("E-UNIT-001", "/unit", binding.kernel.observed_unit, unit)
    except (UnitParseError, TypeError, ValueError) as exc:
        _fail("E-UNIT-001", "/unit", "a recognised intensity unit compatible with the kernel", unit, remedy=str(exc))
    _validate_observed_variables(binding, semantics)

    expected_axes = binding.kernel.observed_axes
    if len(binding.kernel.state_refs) > 1:
        expected_axes = ("state_ref",) + expected_axes
    if axes != tuple(expected_axes):
        _fail(
            "E-OBS-001", "/axes",
            {"ordered_axes": tuple(expected_axes), "policy": "no inferred transpose or broadcasting"},
            axes,
        )
    coordinates = _validate_coordinates(arrays, axes, values.shape)
    if len(binding.kernel.state_refs) > 1 and coordinates["state_ref"] != binding.kernel.state_refs:
        _fail("E-REF-001", "/coordinate__state_ref", binding.kernel.state_refs, coordinates["state_ref"])

    reasons = _validate_missing_reasons(arrays, missing)
    detection_limit = binding.kernel.operator_ref.get("detection_limit")
    raw_reason = arrays.get("missing_reason")
    reason_array = raw_reason if raw_reason is not None and raw_reason.shape == missing.shape else None
    _validate_censoring(values, missing, reasons, detection_limit, reason_array)
    design, coordinate_declaration = _validate_design_and_coordinates(binding, axes)
    time, n_slices = _validate_time(binding, coordinates)
    _validate_claims(binding, time["kind"], n_slices)
    _validate_latent_decoder(binding)

    spec = binding.observation_spec
    readiness = DataReadinessReport(
        observation_binding_ready=True,
        simulation_ready=False,
        fit_ready=False,
        identify_ready=False,
        time_kind=time["kind"],
        n_time_slices=n_slices,
        scope="observation_binding_only",
        disabled_claims=_DISABLED_CLAIMS,
    )
    return IntensityDataset(
        observation_id=binding.observation_id,
        values=values,
        axes=axes,
        unit=unit,
        semantics=semantics,
        missing_mask=missing,
        missing_reasons=reasons,
        coordinates=coordinates,
        state_refs=binding.kernel.state_refs,
        dataset_ref=binding.dataset_ref,
        file_sha256=digest,
        time=time,
        design=design,
        model_summary={
            "model_digest": binding.model_digest,
            "problem_digest": binding.problem_digest,
            "state_refs": binding.kernel.state_refs,
        },
        observation_spec_summary={
            "observation_spec_digest": binding.observation_spec_digest,
            "coordinate_declaration": coordinate_declaration,
        },
        kernel_summary={
            "observation_id": binding.kernel.id,
            "kernel_digest": stable_digest(binding.kernel),
            "observed_axes": binding.kernel.observed_axes,
            "observed_unit": binding.kernel.observed_unit,
            "operator_ref": binding.kernel.operator_ref,
            "likelihood_ref": binding.kernel.likelihood_ref,
            "detection_limit": detection_limit,
        },
        descriptive_statistics=_descriptive_statistics(values, missing),
        readiness=readiness,
    )


def validate_intensity_data(binding: DataBinding, path: str | os.PathLike[str]) -> ValidationReport:
    """Return intensity-validation diagnostics instead of raising ``ContractError``."""

    try:
        load_intensity_data(binding, path)
    except ContractError as exc:
        return exc.report
    return ValidationReport()


__all__ = [
    "INTENSITY_SEMANTICS",
    "IntensityDataset",
    "load_intensity_data",
    "validate_intensity_data",
]
