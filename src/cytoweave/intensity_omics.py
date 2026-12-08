"""Distribution-level statistic constraints and evaluation for real intensities.

This module mirrors :mod:`cytoweave.omics` for continuous intensity data.  The
declared constraints use the shared ``omics_statistics`` constraint kind, so the
same aligned residual evaluator is used; only the observed-statistic
construction and the dataset type differ.

Two properties are specific to intensities:

* statistics are computed over **unmasked observed elements only** and are not
  moments of the pre-censoring population;
* a reduction axis must be declared explicitly, because an intensity panel has
  no cell axis from which to infer one.

Nothing here fits, simulates or identifies: an evaluation without aligned
predicted statistics stays ``NOT_TESTABLE``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._numeric import representable_float
from ._omics_checks import (
    resolve_reduce_axes,
    select_per_statistic,
    statistic_unit,
    validate_scale,
    verify_cached_likelihood,
)
from ._omics_report import ConstraintIdMixin, ReportMixin
from .constraints import (
    ConstraintReport,
    ObjectiveReport,
    evaluate_constraints,
    objective,
)
from .errors import FrozenMap, TestStatus, contract_error
from .intensity_data import IntensityDataset
from .lifecycle import add_constraint
from .observation import DataBinding, LogProb, log_prob
from .specs import ConstraintSpec, ConstraintStage, Hardness, ProblemSpec, stable_digest, validate_problem


_STATISTICS = ("mean", "variance")
_CENSORING_NOTE = (
    "statistics cover unmasked observed elements only; they are not moments of the "
    "pre-censoring population"
)


def _fail(
    path: str,
    expected: Any,
    actual: Any,
    *,
    code: str = "E-SCHEMA-001",
    stage: str = "fit",
    remedy: str = "",
) -> None:
    raise contract_error(code, path, expected, actual, stage=stage, blocking_scope=stage, remedy=remedy)


def _validate_binding_dataset(binding: DataBinding, dataset: IntensityDataset) -> None:
    if not isinstance(binding, DataBinding) or not isinstance(dataset, IntensityDataset):
        _fail(
            "/binding", "a DataBinding and its loaded IntensityDataset",
            (type(binding).__name__, type(dataset).__name__),
        )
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
            _fail(path, expected, actual, code="E-REF-001")


def _reduce_axes(dataset: IntensityDataset, axes: Sequence[str] | None) -> tuple[str, ...]:
    return resolve_reduce_axes(
        dataset.axes, axes,
        missing_expected="an explicitly declared reduction axis for intensity panels",
        missing_remedy="An intensity panel has no cell axis; declare the axis to reduce over.",
        fail=_fail,
    )


def _summarize_intensities(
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
    mean = total / safe_count
    variance = np.maximum(total_square / safe_count - mean * mean, 0.0)
    return {
        "mean": np.where(active, mean, 0.0),
        "variance": np.where(active, variance, 0.0),
        "mask": active,
        "n_valid": n_valid,
    }


def observed_intensity_statistics(
    dataset: IntensityDataset,
    *,
    reduce_axes: Sequence[str],
) -> FrozenMap:
    """Return masked per-group statistics over observed intensity elements."""

    if not isinstance(dataset, IntensityDataset):
        _fail("/dataset", "IntensityDataset", type(dataset).__name__)
    reduced = _reduce_axes(dataset, reduce_axes)
    summary = _summarize_intensities(dataset.values, dataset.missing_mask, dataset.axes, reduced)
    residual_axes = tuple(axis for axis in dataset.axes if axis not in reduced)
    return FrozenMap({
        "statistics": {name: summary[name] for name in _STATISTICS},
        "mask": summary["mask"],
        "n_valid": summary["n_valid"],
        "axes": residual_axes,
        "reduce_axes": reduced,
        "coordinates": {axis: dataset.coordinates[axis] for axis in residual_axes},
        "ddof": 0,
        "scope": _CENSORING_NOTE,
    })


def intensity_statistics(
    constraint_id: str,
    dataset: IntensityDataset,
    statistic: str,
    *,
    hardness: Hardness | str,
    reduce_axes: Sequence[str],
    weight: float | None = None,
    scale: Any = 1.0,
    tolerance: Any = 0.0,
) -> ConstraintSpec:
    """Declare one aligned observed-intensity statistic residual block."""

    if statistic not in _STATISTICS:
        _fail("/statistic", f"one of {_STATISTICS}", statistic)
    if not isinstance(dataset, IntensityDataset):
        _fail("/dataset", "IntensityDataset", type(dataset).__name__)
    try:
        level = Hardness(hardness)
    except (TypeError, ValueError):
        _fail("/hardness", "explicit HARD, SOFT, or TEST", hardness)
    if level is Hardness.SOFT:
        soft_weight = representable_float(weight)
        if soft_weight is None or soft_weight <= 0:
            _fail("/weight", "a finite positive SOFT weight", weight, code="E-NUM-001")
    else:
        soft_weight = None
    summary = observed_intensity_statistics(dataset, reduce_axes=reduce_axes)
    residual_axes = tuple(summary["axes"])
    residual_shape = tuple(np.asarray(summary["mask"]).shape)
    normalized_scale = validate_scale(scale, residual_shape, fail=_fail)
    semantics = {
        "statistic": statistic,
        "observation_id": dataset.observation_id,
        "dataset_sha256": dataset.file_sha256,
        "data_axes": dataset.axes,
        "data_shape": dataset.shape,
        "data_coordinates": dataset.coordinates,
        "data_semantics": dataset.semantics,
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
        "unit": statistic_unit(dataset, statistic),
        "weight": soft_weight,
        "scale": normalized_scale,
        "sampling": {
            "reduce_axes": summary["reduce_axes"],
            "observed_missing_mask": "excluded before grouping",
            "censoring": _CENSORING_NOTE,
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
            "evidence": "distribution-level intensity statistic; not a trajectory",
        },
        stage=ConstraintStage.DISTRIBUTION,
        requires=("omics_prediction", "reference_statistics"),
        semantics=semantics,
        tolerance=tolerance,
        provenance={
            "type": "intensity_descriptive_statistic",
            "dataset_ref": dataset.dataset_ref,
            "dataset_sha256": dataset.file_sha256,
            "observation_spec_digest": dataset.observation_spec_summary["observation_spec_digest"],
            "ddof": 0,
            "censoring": _CENSORING_NOTE,
        },
        hardness=level,
    )


@dataclass(frozen=True)
class IntensityConstraintBundle(ConstraintIdMixin):
    """An immutable derived problem plus its original binding and dataset."""

    problem: ProblemSpec
    binding: DataBinding
    dataset: IntensityDataset
    summary: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "summary", self.summary if isinstance(self.summary, FrozenMap) else FrozenMap(self.summary),
        )


def inject_intensity_omics_constraints(
    binding: DataBinding,
    dataset: IntensityDataset,
    *,
    statistics: Sequence[str] = _STATISTICS,
    reduce_axes: Sequence[str],
    hardness: Hardness | str = "SOFT",
    weights: Any = 1.0,
    scales: Any = 1.0,
    tolerances: Any = 0.0,
    prefix: str | None = None,
) -> IntensityConstraintBundle:
    """Derive a problem with independent intensity statistic blocks."""

    _validate_binding_dataset(binding, dataset)
    selected = tuple(statistics)
    if isinstance(statistics, (str, bytes)) or not selected or len(set(selected)) != len(selected):
        _fail("/statistics", "a non-empty unique sequence of statistic names", statistics)
    if any(statistic not in _STATISTICS for statistic in selected):
        _fail("/statistics", f"a subset of {_STATISTICS}", selected)
    base = f"{dataset.observation_id}_intensity" if prefix is None else prefix
    if not isinstance(base, str) or not base:
        _fail("/prefix", "a non-empty constraint-ID prefix", prefix)

    model = binding.problem.model
    added: list[ConstraintSpec] = []
    for statistic in selected:
        constraint = intensity_statistics(
            f"{base}_{statistic}", dataset, statistic,
            hardness=hardness, reduce_axes=reduce_axes,
            weight=select_per_statistic(weights, statistic, "weights", fail=_fail),
            scale=select_per_statistic(scales, statistic, "scales", fail=_fail),
            tolerance=select_per_statistic(tolerances, statistic, "tolerances", fail=_fail),
        )
        model = add_constraint(model, constraint)
        added.append(constraint)
    problem = binding.problem.updated(model=model)
    validate_problem(problem).raise_on_error()
    if problem.model.channels != binding.problem.model.channels:
        raise AssertionError("intensity omics injection must not alter reaction channels")

    summary = FrozenMap({
        "observation_id": dataset.observation_id,
        "dataset_sha256": dataset.file_sha256,
        "source_problem_digest": binding.problem_digest,
        "problem_digest": problem.problem_digest,
        "source_model_digest": binding.model_digest,
        "model_digest": problem.model.model_digest,
        "added_constraint_ids": tuple(item.id for item in added),
        "statistic_constraint_ids": tuple(item.id for item in added),
        "dynamic_constraint_ids": (),
        "statistics": selected,
        "reduce_axes": tuple(added[0].semantics["reduce_axes"]),
        "time_kind": dataset.time["kind"],
        "n_time_slices": dataset.readiness.n_time_slices,
        "likelihood_route": "binding.kernel + dataset + latent simulation -> log_prob -> objective.likelihood_term (exactly once)",
        "statistic_route": "independent intensity statistic residuals; never a second intensity likelihood",
        "scope": _CENSORING_NOTE,
        "fit_ready": False,
        "identify_ready": False,
        "soft_differentiable_fit_ready": False,
        "disabled_claims": tuple(dict.fromkeys(
            dataset.readiness.disabled_claims + ("sample_axis_as_physical_time", "soft_constraint_gradient_fit"),
        )),
    })
    return IntensityConstraintBundle(problem, binding, dataset, summary)


@dataclass(frozen=True)
class IntensityOmicsEvaluation(ReportMixin):
    """Constraint, likelihood and scalar-objective evidence kept separate."""

    constraint_report: ConstraintReport
    likelihood: LogProb | None
    objective: ObjectiveReport
    summary: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "summary", self.summary if isinstance(self.summary, FrozenMap) else FrozenMap(self.summary),
        )


def evaluate_intensity_omics_constraints(
    bundle: IntensityConstraintBundle,
    prediction: Any = None,
    *,
    simulation: Any = None,
    likelihood: LogProb | None = None,
    result: Any = None,
    data: Mapping[str, Any] | None = None,
    regularizers: Any = None,
) -> IntensityOmicsEvaluation:
    """Evaluate aligned intensity statistics and aggregate a likelihood once.

    Predictions must be explicit aligned statistics; predicted raw intensities
    are not summarized here, because the statistic definition depends on the
    declared censoring mechanism.  A cached ``LogProb`` is reusable only
    together with the latent simulation from which it was computed.
    """

    if not isinstance(bundle, IntensityConstraintBundle):
        _fail("/bundle", "IntensityConstraintBundle", type(bundle).__name__)
    if likelihood is not None:
        if not isinstance(likelihood, LogProb):
            _fail("/likelihood", "LogProb returned by observation.log_prob", type(likelihood).__name__)
        if simulation is None:
            _fail(
                "/likelihood", "the latent simulation the cached LogProb was computed from", "missing",
                code="E-REF-001",
                remedy="A precomputed LogProb is only reusable together with its latent evidence.",
            )
        verify_cached_likelihood(
            bundle.binding, bundle.dataset, likelihood, simulation,
            {
                bundle.problem.problem_digest,
                str(bundle.summary.get("source_problem_digest", "")),
                bundle.binding.problem_digest,
            },
            fail=_fail,
        )
        if likelihood.observation_id != bundle.binding.observation_id:
            _fail(
                "/likelihood/observation_id", bundle.binding.observation_id, likelihood.observation_id,
                code="E-REF-001",
            )
        if likelihood.kernel_summary.get("kernel_digest") != stable_digest(bundle.binding.kernel):
            _fail(
                "/likelihood/kernel_summary", stable_digest(bundle.binding.kernel),
                likelihood.kernel_summary.get("kernel_digest"), code="E-REF-001",
            )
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
        _fail("/prediction", "one prediction source", "both argument and data/omics_prediction")
    if prediction is not None:
        if not isinstance(prediction, Mapping) or "statistics" not in prediction:
            _fail(
                "/prediction", "explicit aligned predicted statistics for intensity panels",
                prediction,
                remedy="Predicted raw intensities are not summarized; supply aligned statistics.",
            )
        evidence["omics_prediction"] = prediction
    runtime_result = {} if result is None else result
    report = evaluate_constraints(bundle.problem, runtime_result, evidence)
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
        "time_gate_reason": None,
        "fit_ready": False,
        "identify_ready": False,
        "soft_differentiable_fit_ready": False,
        "scope": _CENSORING_NOTE,
    })
    return IntensityOmicsEvaluation(report, likelihood_record, scalar, summary)


__all__ = [
    "IntensityConstraintBundle",
    "IntensityOmicsEvaluation",
    "evaluate_intensity_omics_constraints",
    "inject_intensity_omics_constraints",
    "intensity_statistics",
    "observed_intensity_statistics",
]
