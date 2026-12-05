"""Composable omics-statistic constraints and single-route count objectives.

Raw observed counts remain owned by :func:`cytoweave.observation.log_prob`.
This module adds independent descriptive-statistic residuals; it never converts
those counts into a second likelihood or a bare MSE.  Prediction arrays must
carry exactly the observed axes, shape, and coordinates.  No cell, gene, or
pseudotime axis is promoted to physical time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
import numbers
from typing import Any, NoReturn

import numpy as np

from .constraints import (
    ConstraintReport,
    ObjectiveReport,
    evaluate_constraints,
    objective,
)
from .data import CountDataset
from .errors import FrozenMap, TestStatus, contract_error
from .lifecycle import add_constraint
from .observation import DataBinding, LogProb, log_prob, simulation_summary
from .specs import ConstraintSpec, ConstraintStage, Hardness, ProblemSpec, stable_digest, validate_problem


_STATISTICS = ("mean", "variance", "zero_proportion")
_FPE_KINDS = frozenset({"fpe_number_density_residual", "fpe_probability_residual"})


def _fail(
    path: str,
    expected: Any,
    actual: Any,
    *,
    code: str = "E-SCHEMA-001",
    stage: str = "model",
    remedy: str = "",
) -> NoReturn:
    raise contract_error(code, path, expected, actual, stage=stage, blocking_scope=stage, remedy=remedy)


def _statistic_unit(dataset: CountDataset, statistic: str) -> str:
    if statistic == "mean":
        return dataset.unit
    if statistic == "variance":
        return f"{dataset.unit}^2"
    return "1"


def _validate_binding_dataset(binding: DataBinding, dataset: CountDataset) -> None:
    if not isinstance(binding, DataBinding) or not isinstance(dataset, CountDataset):
        _fail("/binding", "a DataBinding and its loaded CountDataset", (type(binding).__name__, type(dataset).__name__))
    checks = (
        (dataset.observation_id == binding.observation_id, "/dataset/observation_id", binding.observation_id, dataset.observation_id),
        (dataset.file_sha256 == binding.dataset_ref["sha256"].lower(), "/dataset/file_sha256", binding.dataset_ref["sha256"], dataset.file_sha256),
        (dataset.state_refs == binding.kernel.state_refs, "/dataset/state_refs", binding.kernel.state_refs, dataset.state_refs),
        (dataset.model_summary.get("model_digest") == binding.model_digest, "/dataset/model_summary/model_digest", binding.model_digest, dataset.model_summary.get("model_digest")),
        (dataset.model_summary.get("problem_digest") == binding.problem_digest, "/dataset/model_summary/problem_digest", binding.problem_digest, dataset.model_summary.get("problem_digest")),
        (dataset.observation_spec_summary.get("observation_spec_digest") == binding.observation_spec_digest, "/dataset/observation_spec_summary", binding.observation_spec_digest, dataset.observation_spec_summary.get("observation_spec_digest")),
        (dataset.kernel_summary.get("kernel_digest") == stable_digest(binding.kernel), "/dataset/kernel_summary/kernel_digest", stable_digest(binding.kernel), dataset.kernel_summary.get("kernel_digest")),
    )
    for passed, path, expected, actual in checks:
        if not passed:
            _fail(path, expected, actual, code="E-REF-001", stage="fit")


def _default_reduce_axes(dataset: CountDataset) -> tuple[str, ...]:
    declaration = dataset.observation_spec_summary.get("coordinate_declaration", {})
    cell_axis = declaration.get("cell_key") if isinstance(declaration, Mapping) else None
    if not isinstance(cell_axis, str) or cell_axis not in dataset.axes:
        _fail("/reduce_axes", "an explicit reduction axis, or a declared cell_key in the data axes", cell_axis)
    return (cell_axis,)


def _reduce_axes(dataset: CountDataset, axes: Sequence[str] | None) -> tuple[str, ...]:
    selected = _default_reduce_axes(dataset) if axes is None else tuple(axes)
    if isinstance(axes, (str, bytes)):
        _fail("/reduce_axes", "a sequence of declared data axis names", axes)
    if not selected or len(set(selected)) != len(selected) or any(axis not in dataset.axes for axis in selected):
        _fail("/reduce_axes", "unique declared data axis names", selected)
    return selected


def _summarize_counts(
    values: np.ndarray,
    missing_mask: np.ndarray,
    axes: tuple[str, ...],
    reduce_axes: tuple[str, ...],
) -> dict[str, np.ndarray]:
    reduce_indices = tuple(axes.index(axis) for axis in reduce_axes)
    valid = ~np.asarray(missing_mask, dtype=bool)
    raw = np.asarray(values, dtype=float)
    n_valid = np.sum(valid, axis=reduce_indices)
    active = n_valid > 0
    safe_count = np.where(active, n_valid, 1)
    total = np.sum(np.where(valid, raw, 0.0), axis=reduce_indices)
    total_square = np.sum(np.where(valid, raw * raw, 0.0), axis=reduce_indices)
    zeros = np.sum(valid & (raw == 0), axis=reduce_indices)
    mean = total / safe_count
    variance = np.maximum(total_square / safe_count - mean * mean, 0.0)
    zero_proportion = zeros / safe_count
    # Inactive entries are inert placeholders and are always excluded by mask.
    return {
        "mean": np.where(active, mean, 0.0),
        "variance": np.where(active, variance, 0.0),
        "zero_proportion": np.where(active, zero_proportion, 0.0),
        "mask": active,
        "n_valid": n_valid,
    }


def observed_omics_statistics(
    dataset: CountDataset,
    *,
    reduce_axes: Sequence[str] | None = None,
) -> FrozenMap:
    """Return masked per-group statistics with population variance (ddof=0)."""

    if not isinstance(dataset, CountDataset):
        _fail("/dataset", "CountDataset", type(dataset).__name__, stage="fit")
    reduced = _reduce_axes(dataset, reduce_axes)
    summary = _summarize_counts(dataset.values, dataset.missing_mask, dataset.axes, reduced)
    residual_axes = tuple(axis for axis in dataset.axes if axis not in reduced)
    return FrozenMap({
        "statistics": {name: summary[name] for name in _STATISTICS},
        "mask": summary["mask"],
        "n_valid": summary["n_valid"],
        "axes": residual_axes,
        "reduce_axes": reduced,
        "coordinates": {axis: dataset.coordinates[axis] for axis in residual_axes},
        "ddof": 0,
    })


def _scale(scale: Any, shape: tuple[int, ...]) -> Any:
    array = np.asarray(scale, dtype=float)
    if array.ndim == 0:
        value = float(array)
        if not math.isfinite(value) or value <= 0:
            _fail("/scale", "a finite positive scalar", scale, code="E-NUM-001")
        return value
    if array.shape != shape or not np.all(np.isfinite(array)) or np.any(array <= 0):
        _fail("/scale", f"a finite positive scalar or array with shape {shape}", scale, code="E-NUM-001")
    return array


def omics_statistics(
    constraint_id: str,
    dataset: CountDataset,
    statistic: str,
    *,
    hardness: Hardness | str,
    reduce_axes: Sequence[str] | None = None,
    weight: float | None = None,
    scale: Any = 1.0,
    tolerance: Any = 0.0,
) -> ConstraintSpec:
    """Declare one aligned observed-statistic residual block.

    ``weight`` is required for SOFT and ignored for TEST/HARD.  The observed
    values and masks are frozen into the declaration so later evaluation cannot
    silently switch datasets.  Missing groups never become zero-pass evidence.
    """

    if statistic not in _STATISTICS:
        _fail("/statistic", f"one of {_STATISTICS}", statistic)
    if not isinstance(dataset, CountDataset):
        _fail("/dataset", "CountDataset", type(dataset).__name__)
    try:
        level = Hardness(hardness)
    except (TypeError, ValueError):
        _fail("/hardness", "explicit HARD, SOFT, or TEST", hardness)
    if level is Hardness.SOFT:
        if isinstance(weight, bool) or not isinstance(weight, numbers.Real) or not math.isfinite(float(weight)) or weight <= 0:
            _fail("/weight", "a finite positive SOFT weight", weight, code="E-NUM-001")
    summary = observed_omics_statistics(dataset, reduce_axes=reduce_axes)
    residual_axes = tuple(summary["axes"])
    residual_shape = tuple(np.asarray(summary["mask"]).shape)
    normalized_scale = _scale(scale, residual_shape)
    semantics = {
        "statistic": statistic,
        "observation_id": dataset.observation_id,
        "dataset_sha256": dataset.file_sha256,
        "data_axes": dataset.axes,
        "data_shape": dataset.shape,
        "data_coordinates": dataset.coordinates,
        "residual_axes": residual_axes,
        "residual_shape": residual_shape,
        "residual_coordinates": summary["coordinates"],
        "reduce_axes": summary["reduce_axes"],
        "observed": summary["statistics"][statistic],
        "observed_mask": summary["mask"],
        "observed_data_missing_mask": dataset.missing_mask,
        "observed_n_valid": summary["n_valid"],
        "ddof": 0,
        "time": dataset.time,
        "unit": _statistic_unit(dataset, statistic),
        "weight": float(weight) if level is Hardness.SOFT else None,
        "scale": normalized_scale,
        "sampling": {
            "reduce_axes": summary["reduce_axes"],
            "observed_missing_mask": "excluded before grouping",
            "prediction_alignment": "exact axes, shape and coordinates; no transpose or broadcasting",
        },
        "reduction": "sum_of_squares",
    }
    return ConstraintSpec(
        id=constraint_id,
        kind="omics_statistics",
        scope={
            "observation_id": dataset.observation_id,
            "statistic": statistic,
            "residual_axes": residual_axes,
            "residual_coordinates": summary["coordinates"],
            "time_kind": dataset.time["kind"],
            "evidence": "distribution-level statistic; not a cell-axis trajectory",
        },
        stage=ConstraintStage.DISTRIBUTION,
        requires=("omics_prediction", "reference_statistics"),
        semantics=semantics,
        tolerance=tolerance,
        provenance={
            "type": "omics_descriptive_statistic",
            "dataset_ref": dataset.dataset_ref,
            "dataset_sha256": dataset.file_sha256,
            "observation_spec_digest": dataset.observation_spec_summary["observation_spec_digest"],
            "ddof": 0,
        },
        hardness=level,
    )


def _per_statistic(value: Any, statistic: str, name: str) -> Any:
    if isinstance(value, Mapping):
        if statistic not in value:
            _fail(f"/{name}", f"an entry for every requested statistic; missing {statistic!r}", value)
        return value[statistic]
    return value


@dataclass(frozen=True)
class OmicsConstraintBundle:
    """An immutable derived problem plus its original binding and dataset."""

    problem: ProblemSpec
    binding: DataBinding
    dataset: CountDataset
    summary: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "summary", self.summary if isinstance(self.summary, FrozenMap) else FrozenMap(self.summary))

    @property
    def constraint_ids(self) -> tuple[str, ...]:
        return tuple(self.summary["added_constraint_ids"])


def inject_omics_constraints(
    binding: DataBinding,
    dataset: CountDataset,
    *,
    statistics: Sequence[str] = _STATISTICS,
    reduce_axes: Sequence[str] | None = None,
    hardness: Hardness | str = "SOFT",
    weights: Any = 1.0,
    scales: Any = 1.0,
    tolerances: Any = 0.0,
    prefix: str | None = None,
    fpe_constraint: ConstraintSpec | None = None,
) -> OmicsConstraintBundle:
    """Derive a problem with independent statistic blocks and no model mutation."""

    _validate_binding_dataset(binding, dataset)
    selected = tuple(statistics)
    if isinstance(statistics, (str, bytes)) or not selected or len(set(selected)) != len(selected):
        _fail("/statistics", "a non-empty unique sequence of statistic names", statistics)
    if any(statistic not in _STATISTICS for statistic in selected):
        _fail("/statistics", f"a subset of {_STATISTICS}", selected)
    if fpe_constraint is not None and (
        not isinstance(fpe_constraint, ConstraintSpec) or fpe_constraint.kind not in _FPE_KINDS
    ):
        _fail("/fpe_constraint", "an FPE number-density or probability ConstraintSpec", fpe_constraint)
    base = f"{dataset.observation_id}_omics" if prefix is None else prefix
    if not isinstance(base, str) or not base:
        _fail("/prefix", "a non-empty constraint-ID prefix", prefix)

    model = binding.problem.model
    added: list[ConstraintSpec] = []
    for statistic in selected:
        constraint = omics_statistics(
            f"{base}_{statistic}", dataset, statistic,
            hardness=hardness, reduce_axes=reduce_axes,
            weight=_per_statistic(weights, statistic, "weights"),
            scale=_per_statistic(scales, statistic, "scales"),
            tolerance=_per_statistic(tolerances, statistic, "tolerances"),
        )
        model = add_constraint(model, constraint)
        added.append(constraint)
    if fpe_constraint is not None:
        model = add_constraint(model, fpe_constraint)
        added.append(fpe_constraint)
    problem = binding.problem.updated(model=model)
    validate_problem(problem).raise_on_error()
    if problem.model.channels != binding.problem.model.channels:
        raise AssertionError("omics injection must not alter reaction or regulatory channels")

    dynamic_ids = tuple(item.id for item in added if item.kind in _FPE_KINDS)
    statistic_ids = tuple(item.id for item in added if item.kind == "omics_statistics")
    summary = FrozenMap({
        "observation_id": dataset.observation_id,
        "dataset_sha256": dataset.file_sha256,
        "source_problem_digest": binding.problem_digest,
        "problem_digest": problem.problem_digest,
        "source_model_digest": binding.model_digest,
        "model_digest": problem.model.model_digest,
        "added_constraint_ids": tuple(item.id for item in added),
        "statistic_constraint_ids": statistic_ids,
        "dynamic_constraint_ids": dynamic_ids,
        "statistics": selected,
        "reduce_axes": tuple(added[0].semantics["reduce_axes"]) if statistic_ids else _reduce_axes(dataset, reduce_axes),
        "time_kind": dataset.time["kind"],
        "n_time_slices": dataset.readiness.n_time_slices,
        "likelihood_route": "binding.kernel + dataset + latent simulation -> log_prob -> objective.likelihood_term (exactly once)",
        "statistic_route": "independent omics_statistics residuals; never a second count likelihood",
        "scope": "aligned distribution statistics plus only explicitly supplied dynamic evidence",
        "fit_ready": False,
        "identify_ready": False,
        "soft_differentiable_fit_ready": False,
        "disabled_claims": tuple(dict.fromkeys(dataset.readiness.disabled_claims + ("cell_axis_as_physical_time", "soft_constraint_gradient_fit"))),
    })
    return OmicsConstraintBundle(problem, binding, dataset, summary)


def _aligned_coordinates(
    supplied: Any,
    expected: Mapping[str, tuple[Any, ...]],
    axes: tuple[str, ...],
) -> dict[str, tuple[Any, ...]]:
    if not isinstance(supplied, Mapping) or set(supplied) != set(axes):
        raise ValueError(f"coordinates must explicitly cover exactly {axes}")
    result = {}
    for axis in axes:
        values = tuple(supplied[axis])
        if values != tuple(expected[axis]):
            raise ValueError(f"coordinate order for {axis!r} must exactly match the observed data")
        result[axis] = values
    return result


def _counts_prediction(
    declaration: Any,
    spec: ConstraintSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(declaration, Mapping):
        raise ValueError("predicted counts require values, axes and coordinates")
    values = np.asarray(declaration.get("values"), dtype=float)
    axes = tuple(declaration.get("axes", ()))
    expected_axes = tuple(spec.semantics["data_axes"])
    expected_shape = tuple(spec.semantics["data_shape"])
    if axes != expected_axes or values.shape != expected_shape:
        raise ValueError(f"predicted counts must have axes {expected_axes} and shape {expected_shape}")
    coordinates = _aligned_coordinates(declaration.get("coordinates"), spec.semantics["data_coordinates"], axes)
    del coordinates  # validated alignment is recorded by the caller metadata
    missing = declaration.get("missing_mask")
    if missing is None:
        missing_array = np.zeros(expected_shape, dtype=bool)
    else:
        missing_array = np.asarray(missing)
        if missing_array.shape != expected_shape or not np.issubdtype(missing_array.dtype, np.bool_):
            raise ValueError("predicted missing_mask must be boolean and exactly match the count shape")
    data_missing = np.asarray(spec.semantics.get("observed_data_missing_mask", ()), dtype=bool)
    if data_missing.shape != expected_shape:
        raise ValueError("the constraint is missing its full observed-data missing mask")
    combined_missing = data_missing | missing_array
    if not np.all(np.isfinite(values[~combined_missing])) or np.any(values[~combined_missing] < 0):
        raise ValueError("active predicted counts must be finite and non-negative")
    return values, combined_missing, missing_array


def _explicit_prediction(
    declaration: Any,
    spec: ConstraintSpec,
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(declaration, Mapping):
        raise ValueError("an explicit statistic requires values, axes and coordinates")
    values = np.asarray(declaration.get("values"), dtype=float)
    axes = tuple(declaration.get("axes", ()))
    expected_axes = tuple(spec.semantics["residual_axes"])
    expected_shape = tuple(spec.semantics["residual_shape"])
    if axes != expected_axes or values.shape != expected_shape:
        raise ValueError(f"predicted statistic must have axes {expected_axes} and shape {expected_shape}")
    _aligned_coordinates(declaration.get("coordinates"), spec.semantics["residual_coordinates"], axes)
    mask = declaration.get("mask")
    if mask is None:
        active = np.ones(expected_shape, dtype=bool)
    else:
        active = np.asarray(mask)
        if active.shape != expected_shape or not np.issubdtype(active.dtype, np.bool_):
            raise ValueError("explicit-statistic mask must be boolean, active=True, and match the residual shape")
    statistic = spec.semantics["statistic"]
    valid_values = values[active]
    if not np.all(np.isfinite(valid_values)):
        raise ValueError("active predicted statistics must be finite")
    if statistic in {"mean", "variance"} and np.any(valid_values < 0):
        raise ValueError(f"predicted {statistic} must be non-negative")
    if statistic == "zero_proportion" and np.any((valid_values < 0) | (valid_values > 1)):
        raise ValueError("predicted zero_proportion must lie in [0,1]")
    return values, active


def omics_statistic_residual(
    spec: ConstraintSpec,
    prediction: Any,
) -> tuple[np.ndarray, np.ndarray, FrozenMap]:
    """Compute one aligned residual and its active mask, or raise evidence errors."""

    if not isinstance(spec, ConstraintSpec) or spec.kind != "omics_statistics":
        raise ValueError("an omics_statistics ConstraintSpec is required")
    if not isinstance(prediction, Mapping):
        raise ValueError("omics_prediction must contain either counts or statistics")
    has_counts = "counts" in prediction
    has_statistics = "statistics" in prediction
    if has_counts == has_statistics:
        raise ValueError("provide exactly one of predicted counts or explicit predicted statistics")
    statistic = spec.semantics["statistic"]
    observed = np.asarray(spec.semantics["observed"], dtype=float)
    observed_mask = np.asarray(spec.semantics["observed_mask"], dtype=bool)
    if has_counts:
        values, missing, prediction_missing = _counts_prediction(prediction["counts"], spec)
        summary = _summarize_counts(
            values, missing, tuple(spec.semantics["data_axes"]), tuple(spec.semantics["reduce_axes"]),
        )
        predicted = summary[statistic]
        active = observed_mask & summary["mask"]
        source = "aligned_predicted_counts"
        extra = {
            "predicted_n_valid": summary["n_valid"],
            "prediction_missing_count": int(np.count_nonzero(prediction_missing)),
        }
    else:
        declarations = prediction["statistics"]
        if not isinstance(declarations, Mapping) or statistic not in declarations:
            raise ValueError(f"no explicit prediction supplied for statistic {statistic!r}")
        predicted, predicted_mask = _explicit_prediction(declarations[statistic], spec)
        active = observed_mask & predicted_mask
        source = "explicit_aligned_statistic"
        extra = {}
    residual = np.where(active, predicted - observed, 0.0)
    metadata = FrozenMap({
        "statistic": statistic,
        "source": source,
        "observed": observed,
        "predicted": predicted,
        "observed_n_valid": spec.semantics["observed_n_valid"],
        "residual_axes": spec.semantics["residual_axes"],
        "coordinates": spec.semantics["residual_coordinates"],
        "dataset_sha256": spec.semantics["dataset_sha256"],
        "time_kind": spec.semantics["time"]["kind"],
        "ddof": 0,
        "scope": "distribution-level residual; no physical-time axis inferred from cells or pseudotime",
        **extra,
    })
    return residual, active, metadata


@dataclass(frozen=True)
class OmicsEvaluation:
    """Constraint, likelihood, and scalar-objective evidence kept separate."""

    constraint_report: ConstraintReport
    likelihood: LogProb | None
    objective: ObjectiveReport
    summary: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "summary", self.summary if isinstance(self.summary, FrozenMap) else FrozenMap(self.summary))

    @property
    def report(self) -> ConstraintReport:
        return self.constraint_report


def _gated_report(bundle: OmicsConstraintBundle, report: ConstraintReport) -> tuple[ConstraintReport, str | None]:
    dynamic_ids = set(bundle.summary["dynamic_constraint_ids"])
    kind = bundle.dataset.time["kind"]
    slices = bundle.dataset.readiness.n_time_slices
    reason = None
    if kind != "physical":
        reason = f"{kind} coordinates cannot supply physical-time FPE derivatives"
    elif slices == 1:
        reason = "one physical-time snapshot cannot supply an FPE time derivative"
    if reason is None or not dynamic_ids:
        return report, None
    residuals = []
    for item in report.residuals:
        if item.contribution_id not in dynamic_ids:
            residuals.append(item)
            continue
        residuals.append(replace(
            item,
            axes=("residual",),
            values=(),
            mask=(),
            status=TestStatus.NOT_TESTABLE,
            metadata={**dict(item.metadata), "reason": reason, "time_gate": "omics_data_role"},
        ))
    return ConstraintReport(tuple(residuals)), reason


def _verify_cached_likelihood(
    binding: DataBinding,
    dataset: Any,
    likelihood: LogProb,
    simulation: Any,
    allowed_problem_digests: set[str],
) -> None:
    """Refuse a cached LogProb that is not bound to the current evidence."""

    evidence = dict(likelihood.evidence)
    required = ("dataset_sha256", "observation_spec_digest", "problem_digest", "simulation_digest")
    missing = sorted(key for key in required if not evidence.get(key))
    if missing:
        _fail(
            "/likelihood/evidence", f"a LogProb bound to {list(required)}", missing,
            code="E-REF-001", stage="fit",
            remedy="Recompute the likelihood with log_prob; an unbound cached record cannot be reused.",
        )
    if evidence["dataset_sha256"] != dataset.file_sha256:
        _fail(
            "/likelihood/evidence/dataset_sha256", dataset.file_sha256, evidence["dataset_sha256"],
            code="E-REF-001", stage="fit", remedy="A cached likelihood belongs to one dataset only.",
        )
    if evidence["observation_spec_digest"] != binding.observation_spec_digest:
        _fail(
            "/likelihood/evidence/observation_spec_digest", binding.observation_spec_digest,
            evidence["observation_spec_digest"], code="E-REF-001", stage="fit",
            remedy="A cached likelihood belongs to one observation design only.",
        )
    if evidence["problem_digest"] not in allowed_problem_digests:
        _fail(
            "/likelihood/evidence/problem_digest", sorted(allowed_problem_digests),
            evidence["problem_digest"], code="E-REF-001", stage="fit",
            remedy="A cached likelihood belongs to one problem only.",
        )
    current = simulation_summary(binding.kernel, simulation)
    if stable_digest(current) != stable_digest(likelihood.simulation_summary):
        _fail(
            "/likelihood/evidence/simulation_digest", stable_digest(current),
            stable_digest(likelihood.simulation_summary), code="E-REF-001", stage="fit",
            remedy="The cached likelihood was computed from different latent evidence.",
        )


def evaluate_omics_constraints(
    bundle: OmicsConstraintBundle,
    prediction: Any = None,
    *,
    simulation: Any = None,
    likelihood: LogProb | None = None,
    result: Any = None,
    data: Mapping[str, Any] | None = None,
    regularizers: Any = None,
) -> OmicsEvaluation:
    """Evaluate aligned statistics and aggregate a conditional likelihood once.

    ``simulation`` is latent physical-state evidence for the existing
    ``log_prob`` API.  Predicted observed counts are not accepted as a substitute
    latent trajectory.  A cached ``LogProb`` is reusable only together with the
    latent simulation from which it was computed.
    """

    if not isinstance(bundle, OmicsConstraintBundle):
        _fail("/bundle", "OmicsConstraintBundle", type(bundle).__name__, stage="fit")
    if likelihood is not None:
        if not isinstance(likelihood, LogProb):
            _fail("/likelihood", "LogProb returned by observation.log_prob", type(likelihood).__name__, stage="fit")
        if simulation is None:
            _fail(
                "/likelihood", "the latent simulation the cached LogProb was computed from", "missing",
                code="E-REF-001", stage="fit",
                remedy="A precomputed LogProb is only reusable together with its latent evidence.",
            )
        _verify_cached_likelihood(
            bundle.binding, bundle.dataset, likelihood, simulation,
            {
                bundle.problem.problem_digest,
                str(bundle.summary.get("source_problem_digest", "")),
                bundle.binding.problem_digest,
            },
        )
        if likelihood.observation_id != bundle.binding.observation_id:
            _fail("/likelihood/observation_id", bundle.binding.observation_id, likelihood.observation_id, code="E-REF-001", stage="fit")
        if likelihood.kernel_summary.get("kernel_digest") != stable_digest(bundle.binding.kernel):
            _fail("/likelihood/kernel_summary", stable_digest(bundle.binding.kernel), likelihood.kernel_summary.get("kernel_digest"), code="E-REF-001", stage="fit")
        likelihood_record = likelihood
        likelihood_evaluations = 0
    elif simulation is not None:
        likelihood_record = log_prob(bundle.binding.kernel, bundle.dataset, simulation)
        likelihood_evaluations = 1
    else:
        likelihood_record = None
        likelihood_evaluations = 0

    evidence = dict(data or {})
    if "omics_prediction" in evidence and prediction is not None:
        _fail("/prediction", "one prediction source", "both argument and data/omics_prediction", stage="fit")
    if prediction is not None:
        evidence["omics_prediction"] = prediction
    runtime_result = {} if result is None else result
    report = evaluate_constraints(bundle.problem, runtime_result, evidence)
    report, gate_reason = _gated_report(bundle, report)
    scalar = objective(report, likelihood=likelihood_record, regularizers=regularizers)
    summary = FrozenMap({
        "problem_digest": bundle.problem.problem_digest,
        "dataset_sha256": bundle.dataset.file_sha256,
        "likelihood_evaluation_count": likelihood_evaluations,
        "likelihood_contribution_id": likelihood_record.contribution_id if likelihood_record is not None else None,
        "likelihood_term": scalar.likelihood_term,
        "likelihood_route_count_in_objective": 1 if likelihood_record is not None else 0,
        "soft_term_ids": tuple(scalar.soft_terms),
        "excluded_contribution_ids": scalar.excluded,
        "time_gate_reason": gate_reason,
        "fit_ready": False,
        "soft_differentiable_fit_ready": False,
    })
    return OmicsEvaluation(report, likelihood_record, scalar, summary)


__all__ = [
    "OmicsConstraintBundle",
    "OmicsEvaluation",
    "evaluate_omics_constraints",
    "inject_omics_constraints",
    "observed_omics_statistics",
    "omics_statistic_residual",
    "omics_statistics",
]
