"""Content-addressed NPZ ingestion for raw count observations.

This module validates data against an existing :class:`DataBinding`; it never
changes a model, problem, reaction channel, or observation kernel.  Successful
loading means only that the observation binding is ready.  In particular, a
cell-by-gene snapshot is not silently reshaped into the time-indexed input of
an ODE fit, and descriptive statistics are not dynamics-validation evidence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
from typing import Any, NoReturn
import zipfile

import numpy as np

from .errors import ContractError, FrozenMap, ValidationReport, contract_error
from .observation import DataBinding
from .specs import stable_digest
from .units import UnitParseError, compatible


_COUNT_SEMANTICS = frozenset({"UMI_count", "read_count", "spectral_count", "ion_count", "ADT_count"})
_TIME_KINDS = frozenset({"physical", "pseudotime", "ordered_sample", "untimed"})
_ABSOLUTE_TIME_CLAIMS = frozenset(
    {
        "absolute_rate",
        "absolute_rates",
        "absolute_half_life",
        "delay",
        "delays",
        "diffusion",
        "drift",
        "growth",
        "half_life",
        "oscillation_period",
        "period",
        "physical_time_derivative",
        "real_time_derivative",
        "time_derivative",
        "unique_diffusion",
        "unique_drift",
        "unique_dynamic_inversion",
        "unique_dynamics",
        "unique_growth",
    }
)
_SNAPSHOT_FORBIDDEN_CLAIMS = frozenset(
    {
        "absolute_rate",
        "absolute_rates",
        "causal_regulatory_direction",
        "individual_trajectory",
        "individual_trajectories",
        "physical_time_derivative",
        "real_time_derivative",
        "time_derivative",
        "unique_diffusion",
        "unique_drift",
        "unique_dynamic_inversion",
        "unique_dynamics",
        "unique_growth",
    }
)
_DISABLED_CLAIMS = (
    "simulation_ready",
    "fit_ready",
    "identify_ready",
    "unique_dynamics_identification",
    "experimental_biology_conclusions",
)


def _fail(
    code: str,
    path: str,
    expected: Any,
    actual: Any,
    *,
    stage: str = "fit",
    remedy: str = "",
) -> NoReturn:
    raise contract_error(
        code,
        path,
        expected,
        actual,
        stage=stage,
        blocking_scope=stage,
        remedy=remedy,
    )


def _readonly(array: Any, dtype: Any) -> np.ndarray:
    result = np.array(array, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _normalized_claim(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def _text_scalar(array: np.ndarray, path: str) -> str:
    if array.ndim != 0 or array.dtype.kind != "U":
        _fail("E-SCHEMA-001", path, "a scalar Unicode string", {"shape": array.shape, "dtype": array.dtype.str})
    value = str(array.item())
    if not value.strip():
        _fail("E-SCHEMA-001", path, "a non-empty scalar Unicode string", value)
    return value


def _required_text(mapping: Mapping[str, Any], key: str, path: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        _fail("E-SCHEMA-001", f"{path}/{key}", "a non-empty string", value)
    return value


def _claim_sequence(value: Any, path: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _fail("E-SCHEMA-001", path, "an ordered sequence of claim IDs", value)
    claims = tuple(_normalized_claim(item) for item in value)
    if any(not item for item in claims):
        _fail("E-SCHEMA-001", path, "non-empty claim IDs", value)
    return claims


@dataclass(frozen=True)
class DataReadinessReport:
    """Capability boundary after ingestion; no fit or identification is implied."""

    observation_binding_ready: bool
    simulation_ready: bool
    fit_ready: bool
    identify_ready: bool
    time_kind: str
    n_time_slices: int | None
    scope: str
    disabled_claims: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "disabled_claims", tuple(self.disabled_claims))

    @property
    def ok(self) -> bool:
        return self.observation_binding_ready


@dataclass(frozen=True)
class CountDataset:
    """Read-only raw counts with immutable alignment and provenance metadata."""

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
        object.__setattr__(self, "values", _readonly(self.values, np.int64))
        object.__setattr__(self, "missing_mask", _readonly(self.missing_mask, bool))
        object.__setattr__(self, "axes", tuple(self.axes))
        object.__setattr__(self, "state_refs", tuple(self.state_refs))
        object.__setattr__(self, "missing_reasons", tuple(self.missing_reasons))
        for name in ("coordinates", "dataset_ref", "time", "design", "model_summary", "observation_spec_summary", "kernel_summary", "descriptive_statistics"):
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


def _read_npz(path: Path) -> tuple[bytes, dict[str, np.ndarray]]:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        _fail("E-REF-001", "/dataset_ref/uri", "a readable NPZ file", str(path), remedy=str(exc))
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
        _fail(
            "E-SCHEMA-001",
            "/dataset_ref",
            "an NPZ archive without object arrays or pickle dependencies",
            type(exc).__name__,
            remedy=str(exc),
        )
    return payload, arrays


def _array(arrays: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    if name not in arrays:
        _fail("E-SCHEMA-001", f"/{name}", "a required NPZ array", "missing")
    array = arrays[name]
    if array.dtype.hasobject:
        _fail("E-SCHEMA-001", f"/{name}", "a non-object array loaded with allow_pickle=False", array.dtype.str)
    return array


def _validate_counts(arrays: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    raw = _array(arrays, "values")
    if np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(raw.dtype, np.integer):
        _fail("E-OBS-001", "/values", "a strict non-boolean integer dtype containing raw counts", raw.dtype.str)
    if np.any(raw < 0) or np.any(raw > np.iinfo(np.int64).max):
        _fail("E-OBS-001", "/values", "counts in [0, int64_max]", "negative or overflowing count")
    values = _readonly(raw, np.int64)

    missing = _array(arrays, "missing_mask")
    if not np.issubdtype(missing.dtype, np.bool_) or missing.shape != values.shape:
        _fail(
            "E-OBS-001",
            "/missing_mask",
            {"dtype": "bool", "shape": values.shape},
            {"dtype": missing.dtype.str, "shape": missing.shape},
        )
    missing = _readonly(missing, bool)

    raw_axes = _array(arrays, "axes")
    if raw_axes.ndim != 1 or raw_axes.dtype.kind != "U" or len(raw_axes) != values.ndim:
        _fail(
            "E-SCHEMA-001",
            "/axes",
            "a one-dimensional Unicode array with one axis per values dimension",
            {"shape": raw_axes.shape, "dtype": raw_axes.dtype.str, "values_ndim": values.ndim},
        )
    axes = tuple(str(item) for item in raw_axes.tolist())
    if any(not axis or axis.strip() != axis for axis in axes) or len(set(axes)) != len(axes):
        _fail("E-SCHEMA-001", "/axes", "unique, non-empty, trimmed axis names", axes)
    return values, missing, axes


def _validate_missing_reasons(arrays: Mapping[str, np.ndarray], missing: np.ndarray) -> tuple[str, ...]:
    if "missing_reason" not in arrays:
        if np.any(missing):
            _fail("E-SCHEMA-001", "/missing_reason", "a reason for every explicitly masked element", "missing")
        return ()
    raw = arrays["missing_reason"]
    if raw.dtype.kind != "U" or not (raw.ndim == 0 or raw.shape == missing.shape):
        _fail(
            "E-SCHEMA-001",
            "/missing_reason",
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


def _validate_coordinates(
    arrays: Mapping[str, np.ndarray],
    axes: tuple[str, ...],
    shape: tuple[int, ...],
) -> FrozenMap:
    coordinates: dict[str, tuple[Any, ...]] = {}
    for axis, size in zip(axes, shape):
        name = f"coordinate__{axis}"
        raw = _array(arrays, name)
        if raw.ndim != 1 or len(raw) != size or raw.dtype.kind not in "iufU":
            _fail(
                "E-SCHEMA-001",
                f"/{name}",
                {"rank": 1, "length": size, "dtype": "finite numeric or Unicode"},
                {"shape": raw.shape, "dtype": raw.dtype.str},
            )
        if raw.dtype.kind == "f" and not np.all(np.isfinite(raw)):
            _fail("E-NUM-001", f"/{name}", "finite coordinate values", "NaN or infinity")
        values = tuple(raw.tolist())
        if raw.dtype.kind == "U" and any(not item or item.strip() != item for item in values):
            _fail("E-SCHEMA-001", f"/{name}", "non-empty, trimmed coordinate IDs", values)
        if len(set(values)) != len(values):
            _fail("E-SCHEMA-001", f"/{name}", "unique IDs within each coordinate axis", values)
        coordinates[axis] = values
    return FrozenMap(coordinates)


def _validate_observed_variables(binding: DataBinding, semantics: str) -> None:
    if semantics not in _COUNT_SEMANTICS:
        _fail("E-OBS-001", "/semantics", f"one of {sorted(_COUNT_SEMANTICS)}", semantics)
    variables = binding.observation_spec.observed_variables
    for index, variable in enumerate(variables):
        if variable.get("data_type") != "integer" or variable.get("support") != "nonnegative_integer":
            _fail("E-OBS-001", f"/observed_variables/{index}", "raw nonnegative integer counts", variable)
        if variable.get("semantics") != semantics:
            _fail(
                "E-REF-001",
                f"/observed_variables/{index}/semantics",
                semantics,
                variable.get("semantics"),
                remedy="The NPZ semantics and observation metadata must describe the same raw count variable.",
            )


def _validate_design_and_coordinates(binding: DataBinding, axes: tuple[str, ...]) -> tuple[FrozenMap, FrozenMap]:
    spec = binding.observation_spec
    design = spec.design
    coordinates = spec.coordinates
    if not isinstance(design, Mapping) or not isinstance(coordinates, Mapping):
        _fail("E-SCHEMA-001", "/design", "design and coordinates mappings", {"design": design, "coordinates": coordinates})
    for key in ("context_key", "batch_key", "sample_manifest_ref"):
        _required_text(design, key, "/design")
    for key in ("sample_key", "entity_axis"):
        _required_text(coordinates, key, "/coordinates")
    if spec.modality == "scrna_seq":
        cell_key = _required_text(coordinates, "cell_key", "/coordinates")
        if cell_key not in axes:
            _fail("E-REF-001", "/coordinates/cell_key", "a declared cell coordinate axis", cell_key)
    if coordinates["entity_axis"] not in axes:
        _fail("E-REF-001", "/coordinates/entity_axis", "a declared entity coordinate axis", coordinates["entity_axis"])
    return FrozenMap(design), FrozenMap(coordinates)


def _validate_time(binding: DataBinding, coordinates: Mapping[str, tuple[Any, ...]]) -> tuple[FrozenMap, int | None]:
    declaration = binding.observation_spec.coordinates.get("time")
    if not isinstance(declaration, Mapping):
        _fail("E-SCHEMA-001", "/coordinates/time", "an explicit time-role mapping", declaration)
    kind = declaration.get("kind")
    if kind not in _TIME_KINDS:
        _fail("E-TIME-001", "/coordinates/time/kind", f"one of {sorted(_TIME_KINDS)}", kind)

    n_slices: int | None = 1 if kind == "untimed" else None
    values_ref = declaration.get("values_ref")
    if kind == "physical":
        _required_text(declaration, "unit", "/coordinates/time")
        _required_text(declaration, "origin", "/coordinates/time")
        values_ref = _required_text(declaration, "values_ref", "/coordinates/time")
        if values_ref not in coordinates:
            _fail("E-REF-001", "/coordinates/time/values_ref", "a declared physical-time coordinate axis", values_ref)
        values = coordinates[values_ref]
        if any(isinstance(item, str) for item in values):
            _fail("E-TIME-001", f"/coordinate__{values_ref}", "finite numeric physical-time values", values)
        n_slices = len(values)
    elif values_ref is not None:
        if not isinstance(values_ref, str) or values_ref not in coordinates:
            _fail("E-REF-001", "/coordinates/time/values_ref", "None or a declared coordinate axis", values_ref)
        n_slices = len(coordinates[values_ref])

    if kind == "pseudotime":
        _required_text(declaration, "pseudotime_model_ref", "/coordinates/time")
        for key in ("algorithm", "input_modality", "direction", "version"):
            _required_text(declaration, key, "/coordinates/time")
    return FrozenMap(declaration), n_slices


def _validate_claims(binding: DataBinding, kind: str, n_slices: int | None) -> None:
    spec = binding.observation_spec
    intended = _claim_sequence(spec.intended_claims, "/intended_claims")
    identifiability = spec.identifiability
    if not isinstance(identifiability, Mapping):
        _fail("E-SCHEMA-001", "/identifiability", "a mapping containing nonidentifiable_claims", identifiability)
    nonidentifiable = _claim_sequence(
        identifiability.get("nonidentifiable_claims"), "/identifiability/nonidentifiable_claims",
    )
    contradictions = sorted(set(intended) & set(nonidentifiable))
    if contradictions:
        _fail(
            "E-CLAIM-001",
            "/intended_claims",
            "no overlap with nonidentifiable_claims",
            contradictions,
            stage="claim",
        )
    if kind != "physical":
        forbidden = sorted(set(intended) & _ABSOLUTE_TIME_CLAIMS)
        if forbidden:
            _fail(
                "E-TIME-001",
                "/intended_claims",
                "no absolute rate, delay, period, or physical-time derivative claims without physical time",
                forbidden,
                stage="claim",
            )
    if n_slices == 1:
        forbidden = sorted(set(intended) & _SNAPSHOT_FORBIDDEN_CLAIMS)
        if forbidden:
            _fail(
                "E-CLAIM-001" if not set(forbidden) & {"individual_trajectory", "individual_trajectories"} else "E-TIME-002",
                "/intended_claims",
                "no unique dynamics, individual trajectory, absolute-rate, or physical-time derivative claim from one snapshot",
                forbidden,
                stage="claim",
            )


def _validate_latent_decoder(binding: DataBinding) -> None:
    state = binding.observation_spec.state
    layers = state.get("dynamic_layers", ()) if isinstance(state, Mapping) else ()
    if "LATENT_COUPLED" in layers:
        decoder = state.get("physical_decoder_ref")
        if not isinstance(decoder, str) or not decoder.strip():
            _fail(
                "E-LATENT-001",
                "/state/physical_decoder_ref",
                "a registered physical decoder for LATENT_COUPLED",
                decoder,
                stage="model",
            )


def _descriptive_statistics(values: np.ndarray, missing: np.ndarray) -> FrozenMap:
    valid = values[~missing].astype(float, copy=False)
    n_valid = int(valid.size)
    return FrozenMap(
        {
            "n_valid": n_valid,
            "n_missing": int(np.count_nonzero(missing)),
            "mean": float(valid.mean()) if n_valid else None,
            "variance": float(valid.var()) if n_valid else None,
            "zero_proportion": float(np.count_nonzero(valid == 0) / n_valid) if n_valid else None,
            "evidence_scope": "descriptive_only_not_dynamics_validation",
        }
    )


def load_count_data(binding: DataBinding, path: str | os.PathLike[str]) -> CountDataset:
    """Load and validate one raw-count NPZ against an immutable data binding.

    The SHA-256 digest is calculated over exactly the bytes passed to NumPy.
    Arrays are copied into read-only buffers.  No transpose, broadcasting,
    normalization, latent correction, or ODE-fit conversion is performed.
    """

    if not isinstance(binding, DataBinding):
        _fail("E-SCHEMA-001", "/binding", "observation.DataBinding", type(binding).__name__)
    source = Path(path)
    payload, arrays = _read_npz(source)
    digest = hashlib.sha256(payload).hexdigest()
    expected_digest = binding.dataset_ref["sha256"].lower()
    if digest != expected_digest:
        _fail("E-REF-001", "/dataset_ref/sha256", expected_digest, digest)

    values, missing, axes = _validate_counts(arrays)
    unit = _text_scalar(_array(arrays, "unit"), "/unit")
    semantics = _text_scalar(_array(arrays, "semantics"), "/semantics")
    try:
        if not compatible(unit, binding.kernel.observed_unit):
            _fail("E-UNIT-001", "/unit", binding.kernel.observed_unit, unit)
    except (UnitParseError, TypeError, ValueError) as exc:
        _fail("E-UNIT-001", "/unit", "a recognised count unit compatible with the kernel", unit, remedy=str(exc))
    _validate_observed_variables(binding, semantics)

    expected_axes = binding.kernel.observed_axes
    if len(binding.kernel.state_refs) > 1:
        expected_axes = ("state_ref",) + expected_axes
    if axes != tuple(expected_axes):
        _fail(
            "E-OBS-001",
            "/axes",
            {"ordered_axes": tuple(expected_axes), "policy": "no inferred transpose or broadcasting"},
            axes,
        )
    coordinates = _validate_coordinates(arrays, axes, values.shape)
    if len(binding.kernel.state_refs) > 1 and coordinates["state_ref"] != binding.kernel.state_refs:
        _fail("E-REF-001", "/coordinate__state_ref", binding.kernel.state_refs, coordinates["state_ref"])

    reasons = _validate_missing_reasons(arrays, missing)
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
    return CountDataset(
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
        },
        descriptive_statistics=_descriptive_statistics(values, missing),
        readiness=readiness,
    )


def validate_count_data(binding: DataBinding, path: str | os.PathLike[str]) -> ValidationReport:
    """Return data-validation diagnostics instead of raising ``ContractError``."""

    try:
        load_count_data(binding, path)
    except ContractError as exc:
        return exc.report
    return ValidationReport()


__all__ = [
    "CountDataset",
    "DataReadinessReport",
    "load_count_data",
    "validate_count_data",
]
