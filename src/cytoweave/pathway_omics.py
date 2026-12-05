"""Stage E3 joint omics observation, calibration and evidence aggregation.

Each modality owns an independent observation kernel, raw-count likelihood,
statistic residual block, sample design and identifiability declaration.  A
joint evaluation combines those already evaluated contributions; it never
normalizes unlike assays into a bare MSE or evaluates one count likelihood as a
statistic residual a second time.

Continuous concentrations are not silently reinterpreted as molecule counts.
:class:`ObservationCalibration` declares the explicit response
``mu[s] = response_scale[s] * x[s]`` with compatible units.  Calibration is an
observation-only view of a latent simulation: the model, problem and reaction
channels are unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import numbers
from typing import Any, NoReturn

import numpy as np

from .constraints import ConstraintReport, ObjectiveReport, objective
from .data import CountDataset
from .errors import FrozenMap, contract_error
from .observation import DataBinding, LogProb, ObservationKernel
from .omics import (
    OmicsConstraintBundle,
    OmicsEvaluation,
    evaluate_omics_constraints,
    inject_omics_constraints,
)
from .specs import ConstraintSpec, FrozenSpec, ProblemSpec, stable_digest, validate_problem
from .units import UnitParseError, compatible, parse_unit


_JOINT_DISABLED_CLAIMS = (
    "cross_modality_normalized_mse",
    "instrument_response_identification",
    "absolute_molecule_number",
    "absolute_rate",
    "unique_dynamics",
    "reaction_flux_from_metabolite_counts",
    "cell_or_sample_axis_as_physical_time",
)


def _fail(
    path: str,
    expected: Any,
    actual: Any,
    *,
    code: str = "E-SCHEMA-001",
    stage: str = "model",
    remedy: str = "",
) -> NoReturn:
    raise contract_error(
        code, path, expected, actual, stage=stage, blocking_scope=stage, remedy=remedy,
    )


@dataclass(frozen=True)
class ObservationCalibration(FrozenSpec):
    """Unit-checked affine-free response from latent states to count means.

    ``response_scale`` has ``response_unit`` and every state uses the declared
    ``input_unit``.  Thus ``response_unit * input_unit`` must be compatible with
    ``output_unit``.  For the E1 concentration states, an effective detection
    volume can be written as ``molecule/mM``.  The response is fixed observation
    metadata, not an automatically identifiable kinetic or instrument parameter.
    """

    calibration_id: str
    version: str
    state_refs: tuple[str, ...]
    input_unit: str
    output_unit: str
    response_unit: str
    response_scales: Mapping[str, float]
    evidence: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "state_refs", tuple(self.state_refs))
        super().__post_init__()
        if not self.calibration_id or not self.version:
            _fail("/calibration", "non-empty calibration_id and version", (self.calibration_id, self.version))
        if not self.state_refs or len(set(self.state_refs)) != len(self.state_refs) or any(
            not isinstance(ref, str) or not ref for ref in self.state_refs
        ):
            _fail("/state_refs", "unique non-empty latent state references", self.state_refs)
        if set(self.response_scales) != set(self.state_refs):
            _fail(
                "/response_scales", "exactly one response for every state reference",
                {"state_refs": self.state_refs, "response_keys": tuple(self.response_scales)},
                code="E-REF-001",
            )
        for ref, value in self.response_scales.items():
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)) or value <= 0:
                _fail(f"/response_scales/{ref}", "a finite positive response scale", value, code="E-NUM-001")
        if not isinstance(self.evidence, Mapping) or not self.evidence:
            _fail("/evidence", "explicit calibration evidence and scope", self.evidence)
        try:
            response_times_state = parse_unit(self.response_unit) * parse_unit(self.input_unit)
            if not compatible(response_times_state, self.output_unit):
                _fail(
                    "/response_unit",
                    f"response_unit * input_unit compatible with {self.output_unit}",
                    {
                        "response_unit": self.response_unit,
                        "input_unit": self.input_unit,
                        "product": response_times_state.canonical,
                        "output_unit": self.output_unit,
                    },
                    code="E-UNIT-002",
                )
        except (UnitParseError, TypeError, ValueError) as exc:
            if isinstance(exc, ValueError) and not isinstance(exc, UnitParseError):
                raise
            _fail("/calibration", "parseable explicit units", str(exc), code="E-UNIT-001")

    @property
    def calibration_digest(self) -> str:
        return stable_digest(self)


@dataclass(frozen=True)
class OmicsModalityInput:
    """One modality's complete data attachment and independent constraint route."""

    modality: str
    binding: DataBinding
    dataset: CountDataset
    calibration: ObservationCalibration
    statistics: tuple[str, ...] = ("mean", "variance", "zero_proportion")
    reduce_axes: tuple[str, ...] | None = None
    hardness: str = "SOFT"
    weights: Any = 1.0
    scales: Any = 1.0
    tolerances: Any = 0.0
    prefix: str | None = None
    fpe_constraint: ConstraintSpec | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "statistics", tuple(self.statistics))
        if self.reduce_axes is not None:
            object.__setattr__(self, "reduce_axes", tuple(self.reduce_axes))


@dataclass(frozen=True)
class JointOmicsConstraintBundle:
    """A full joint problem plus independent per-modality evaluation bundles."""

    source_problem: ProblemSpec
    problem: ProblemSpec
    bundles: Mapping[str, OmicsConstraintBundle]
    calibrations: Mapping[str, ObservationCalibration]
    summary: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "bundles", FrozenMap(self.bundles))
        object.__setattr__(self, "calibrations", FrozenMap(self.calibrations))
        object.__setattr__(self, "summary", self.summary if isinstance(self.summary, FrozenMap) else FrozenMap(self.summary))

    @property
    def modality_order(self) -> tuple[str, ...]:
        return tuple(self.summary["modality_order"])

    @property
    def constraint_ids(self) -> tuple[str, ...]:
        return tuple(self.summary["added_constraint_ids"])


@dataclass(frozen=True)
class JointOmicsEvaluation:
    """Joint objective with separate modality reports and likelihood records."""

    constraint_report: ConstraintReport
    modality_evaluations: Mapping[str, OmicsEvaluation]
    likelihoods: Mapping[str, LogProb]
    objective: ObjectiveReport
    summary: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "modality_evaluations", FrozenMap(self.modality_evaluations))
        object.__setattr__(self, "likelihoods", FrozenMap(self.likelihoods))
        object.__setattr__(self, "summary", self.summary if isinstance(self.summary, FrozenMap) else FrozenMap(self.summary))

    @property
    def report(self) -> ConstraintReport:
        return self.constraint_report

    @property
    def evaluation_digest(self) -> str:
        return stable_digest(self.summary)


def _validate_calibration(
    calibration: ObservationCalibration,
    binding: DataBinding,
) -> None:
    if not isinstance(calibration, ObservationCalibration):
        _fail("/calibration", "ObservationCalibration", type(calibration).__name__)
    kernel = binding.kernel
    if calibration.state_refs != kernel.state_refs:
        _fail(
            "/calibration/state_refs", kernel.state_refs, calibration.state_refs,
            code="E-REF-001", remedy="Do not substitute another molecular layer for the declared observed state.",
        )
    try:
        if not compatible(calibration.output_unit, kernel.observed_unit):
            _fail(
                "/calibration/output_unit", kernel.observed_unit, calibration.output_unit,
                code="E-UNIT-002",
            )
        variables = {item.id: item for item in binding.problem.model.variables}
        for ref in kernel.state_refs:
            variable = variables.get(ref)
            if variable is None:
                _fail("/calibration/state_refs", "declared model variables", ref, code="E-REF-001")
            if not compatible(variable.unit, calibration.input_unit):
                _fail(
                    f"/model/variables/{ref}/unit", calibration.input_unit, variable.unit,
                    code="E-UNIT-002",
                )
    except (UnitParseError, TypeError, ValueError) as exc:
        _fail("/calibration", "compatible parseable state and observation units", str(exc), code="E-UNIT-001")


def calibrate_observation_simulation(
    calibration: ObservationCalibration,
    kernel: ObservationKernel,
    simulation: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a count-unit observation view without changing latent evidence."""

    if not isinstance(kernel, ObservationKernel) or not isinstance(simulation, Mapping):
        _fail(
            "/simulation", "an ObservationKernel and mapping-based latent simulation",
            (type(kernel).__name__, type(simulation).__name__), stage="fit",
        )
    if calibration.state_refs != kernel.state_refs:
        _fail("/calibration/state_refs", kernel.state_refs, calibration.state_refs, code="E-REF-001", stage="fit")
    states = simulation.get("states")
    units = simulation.get("units", simulation.get("state_units"))
    if not isinstance(states, Mapping) or not isinstance(units, Mapping):
        _fail("/simulation", "state and unit mappings for explicit calibration", None, stage="fit")
    transformed_states = dict(states)
    transformed_units = dict(units)
    try:
        # The response product response_unit * input_unit must be converted to the
        # declared output unit; dimension compatibility alone is not equality of
        # numerical scale (1 mM x 1 count/uM is 1000 count, not 1 count).
        product_unit = parse_unit(calibration.response_unit) * parse_unit(calibration.input_unit)
        output_factor = product_unit.conversion_factor_to(calibration.output_unit)
        for ref in kernel.state_refs:
            if ref not in states or ref not in units:
                _fail("/simulation", "calibrated value and unit for every observed state", ref, code="E-REF-001", stage="fit")
            raw = np.asarray(states[ref], dtype=float)
            factor = parse_unit(units[ref]).conversion_factor_to(calibration.input_unit)
            mean = raw * factor * float(calibration.response_scales[ref]) * output_factor
            if not np.all(np.isfinite(mean)) or np.any(mean < 0):
                _fail(
                    f"/simulation/states/{ref}", "finite non-negative calibrated count means", mean,
                    code="E-NUM-001", stage="fit",
                )
            transformed_states[ref] = mean
            transformed_units[ref] = calibration.output_unit
    except (UnitParseError, TypeError, ValueError) as exc:
        _fail("/simulation/units", "units convertible to the calibration input", str(exc), code="E-UNIT-001", stage="fit")
    result = dict(simulation)
    result["states"] = transformed_states
    result["units"] = transformed_units
    result.pop("state_units", None)
    original_digest = simulation.get("simulation_digest", simulation.get("digest"))
    result["latent_simulation_digest"] = original_digest
    result.pop("simulation_digest", None)
    result.pop("digest", None)
    result["observation_calibration"] = {
        "calibration_id": calibration.calibration_id,
        "version": calibration.version,
        "calibration_digest": calibration.calibration_digest,
        "response_unit": calibration.response_unit,
        "input_unit": calibration.input_unit,
        "output_unit": calibration.output_unit,
        "response_scales": dict(calibration.response_scales),
        "product_to_output_factor": output_factor,
        "kernel_scale": kernel.operator_ref.get("scale", 1.0),
    }
    return result


def _data_summary(
    modality: str,
    bundle: OmicsConstraintBundle,
    calibration: ObservationCalibration,
) -> dict[str, Any]:
    dataset = bundle.dataset
    spec = bundle.binding.observation_spec
    readiness = dataset.readiness
    return {
        "modality": modality,
        "observation_id": dataset.observation_id,
        "observation_spec_digest": bundle.binding.observation_spec_digest,
        "kernel_digest": stable_digest(bundle.binding.kernel),
        "likelihood_family": bundle.binding.kernel.likelihood_ref["family"],
        "state_refs": dataset.state_refs,
        "dataset_sha256": dataset.file_sha256,
        "data_axes": dataset.axes,
        "data_shape": dataset.shape,
        "data_coordinates": dataset.coordinates,
        "data_semantics": dataset.semantics,
        "descriptive_statistics": dataset.descriptive_statistics,
        "sample_design": dataset.design,
        "time": dataset.time,
        "intended_claims": spec.intended_claims,
        "nonidentifiable_claims": spec.identifiability.get("nonidentifiable_claims", ()),
        "added_constraint_ids": bundle.constraint_ids,
        "calibration_id": calibration.calibration_id,
        "calibration_digest": calibration.calibration_digest,
        "calibration_evidence": calibration.evidence,
        "readiness": {
            "observation_binding_ready": readiness.observation_binding_ready,
            "simulation_ready": readiness.simulation_ready,
            "fit_ready": readiness.fit_ready,
            "identify_ready": readiness.identify_ready,
            "time_kind": readiness.time_kind,
            "n_time_slices": readiness.n_time_slices,
            "scope": readiness.scope,
        },
    }


def inject_joint_omics_constraints(
    modalities: Sequence[OmicsModalityInput],
) -> JointOmicsConstraintBundle:
    """Bind independent modality routes to one unchanged latent reaction core."""

    if isinstance(modalities, (str, bytes)) or not isinstance(modalities, Sequence) or not modalities:
        _fail("/modalities", "a non-empty ordered sequence of OmicsModalityInput", modalities)
    inputs = tuple(modalities)
    if any(not isinstance(item, OmicsModalityInput) for item in inputs):
        _fail("/modalities", "only OmicsModalityInput entries", [type(item).__name__ for item in inputs])
    names = tuple(item.modality for item in inputs)
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        _fail("/modalities", "unique non-empty modality names", names, code="E-REF-001")
    inputs = tuple(sorted(inputs, key=lambda item: item.modality))

    first = inputs[0]
    if not isinstance(first.binding, DataBinding) or not isinstance(first.dataset, CountDataset):
        _fail("/modalities", "DataBinding and CountDataset in every modality", first.modality)
    source = first.binding.problem
    observation_ids: list[str] = []
    for item in inputs:
        if not isinstance(item.binding, DataBinding) or not isinstance(item.dataset, CountDataset):
            _fail(f"/modalities/{item.modality}", "DataBinding and CountDataset", item.modality)
        if item.binding.problem_digest != source.problem_digest or item.binding.model_digest != source.model_digest:
            _fail(
                f"/modalities/{item.modality}/binding",
                {"problem_digest": source.problem_digest, "model_digest": source.model_digest},
                {"problem_digest": item.binding.problem_digest, "model_digest": item.binding.model_digest},
                code="E-REF-001", stage="fit",
                remedy="All modalities must attach to the same base ProblemSpec before constraints are injected.",
            )
        observation_ids.append(item.binding.observation_id)
        _validate_calibration(item.calibration, item.binding)
    if len(set(observation_ids)) != len(observation_ids):
        _fail("/modalities", "unique observation IDs across modalities", observation_ids, code="E-REF-001")

    bundles: dict[str, OmicsConstraintBundle] = {}
    calibrations: dict[str, ObservationCalibration] = {}
    added_constraints: list[ConstraintSpec] = []
    for item in inputs:
        bundle = inject_omics_constraints(
            item.binding,
            item.dataset,
            statistics=item.statistics,
            reduce_axes=item.reduce_axes,
            hardness=item.hardness,
            weights=item.weights,
            scales=item.scales,
            tolerances=item.tolerances,
            prefix=item.prefix,
            fpe_constraint=item.fpe_constraint,
        )
        bundles[item.modality] = bundle
        calibrations[item.modality] = item.calibration
        by_id = {constraint.id: constraint for constraint in bundle.problem.model.constraints}
        added_constraints.extend(by_id[constraint_id] for constraint_id in bundle.constraint_ids)

    original_ids = tuple(constraint.id for constraint in source.model.constraints)
    added_ids = tuple(constraint.id for constraint in added_constraints)
    duplicates = sorted({item for item in original_ids + added_ids if (original_ids + added_ids).count(item) > 1})
    if duplicates:
        _fail("/constraints", "unique inherited and modality constraint IDs", duplicates, code="E-REF-001")
    joint_model = source.model.updated(constraints=source.model.constraints + tuple(added_constraints))
    joint_problem = source.updated(model=joint_model)
    validate_problem(joint_problem).raise_on_error()
    if joint_problem.model.channels != source.model.channels or joint_problem.model.state_order != source.model.state_order:
        raise AssertionError("joint omics injection must preserve the latent states and reaction channels")

    modality_order = tuple(item.modality for item in inputs)
    disabled = list(_JOINT_DISABLED_CLAIMS)
    for item in inputs:
        disabled.extend(item.dataset.readiness.disabled_claims)
    summary = FrozenMap({
        "source_problem_digest": source.problem_digest,
        "problem_digest": joint_problem.problem_digest,
        "source_model_digest": source.model_digest,
        "model_digest": joint_problem.model.model_digest,
        "modality_order": modality_order,
        "observation_ids": tuple(observation_ids),
        "added_constraint_ids": added_ids,
        "declared_likelihood_contribution_ids": tuple(
            f"{item.binding.kernel.id}:conditional_{item.binding.kernel.likelihood_ref['family']}"
            for item in inputs
        ),
        "declared_likelihood_route_count": len(inputs),
        "likelihood_route": "one independent log_prob per modality; additive joint objective.likelihood_term",
        "statistic_route": "independent per-modality omics_statistics SOFT/TEST residuals; no second count likelihood",
        "calibration_route": "explicit unit-checked concentration-to-count-mean response before log_prob",
        "data_summaries": {
            item.modality: _data_summary(item.modality, bundles[item.modality], item.calibration)
            for item in inputs
        },
        "reaction_channels_unchanged": True,
        "fit_ready": False,
        "identify_ready": False,
        "simulation_ready": False,
        "soft_differentiable_fit_ready": False,
        "disabled_claims": tuple(dict.fromkeys(disabled)),
    })
    return JointOmicsConstraintBundle(source, joint_problem, bundles, calibrations, summary)


def _data_only_bundle(bundle: OmicsConstraintBundle) -> OmicsConstraintBundle:
    """Restrict this evidence evaluation to constraints introduced by omics.

    Inherited trajectory guarantees remain in the full joint problem and need
    their own trajectory evidence.  A cell/sample snapshot must not be recycled
    as a physical trajectory merely to make those HARD blocks pass.
    """

    selected = set(bundle.constraint_ids)
    constraints = tuple(
        item for item in bundle.problem.model.constraints if item.id in selected
    )
    model = bundle.problem.model.updated(constraints=constraints)
    return OmicsConstraintBundle(
        bundle.problem.updated(model=model), bundle.binding, bundle.dataset, bundle.summary,
    )


def _modality_mapping(value: Any, name: str, modalities: tuple[str, ...]) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping) or set(value) - set(modalities):
        _fail(
            f"/{name}", f"a mapping keyed by a subset of {modalities}",
            tuple(value) if isinstance(value, Mapping) else type(value).__name__,
            code="E-REF-001", stage="fit",
        )
    return dict(value)


def _validate_simulation_provenance(
    bundle: JointOmicsConstraintBundle,
    modality: str,
    simulation: Mapping[str, Any],
) -> None:
    expected_model = bundle.source_problem.model_digest
    allowed_problems = {bundle.source_problem.problem_digest, bundle.problem.problem_digest}
    if simulation.get("model_digest") != expected_model or simulation.get("problem_digest") not in allowed_problems:
        _fail(
            f"/simulations/{modality}",
            {"model_digest": expected_model, "problem_digest": tuple(sorted(allowed_problems))},
            {"model_digest": simulation.get("model_digest"), "problem_digest": simulation.get("problem_digest")},
            code="E-REF-001", stage="fit",
            remedy="Declare the common latent model and base/joint problem digest on every modality-specific view.",
        )


def evaluate_joint_omics_constraints(
    bundle: JointOmicsConstraintBundle,
    predictions: Mapping[str, Any] | None = None,
    *,
    simulations: Mapping[str, Mapping[str, Any]] | None = None,
    likelihoods: Mapping[str, LogProb] | None = None,
    results: Mapping[str, Any] | None = None,
    data: Mapping[str, Mapping[str, Any]] | None = None,
    regularizers: Any = None,
) -> JointOmicsEvaluation:
    """Evaluate each modality independently, then aggregate each route once."""

    if not isinstance(bundle, JointOmicsConstraintBundle):
        _fail("/bundle", "JointOmicsConstraintBundle", type(bundle).__name__, stage="fit")
    modalities = bundle.modality_order
    prediction_map = _modality_mapping(predictions, "predictions", modalities)
    simulation_map = _modality_mapping(simulations, "simulations", modalities)
    likelihood_map = _modality_mapping(likelihoods, "likelihoods", modalities)
    result_map = _modality_mapping(results, "results", modalities)
    data_map = _modality_mapping(data, "data", modalities)
    for modality in sorted(set(simulation_map) & set(likelihood_map)):
        calibration = bundle.calibrations[modality]
        cached = likelihood_map[modality]
        bound = cached.evidence.get("calibration_digest") if isinstance(cached.evidence, Mapping) else None
        if bound != calibration.calibration_digest:
            _fail(
                f"/likelihoods/{modality}/evidence/calibration_digest",
                calibration.calibration_digest, bound, code="E-REF-001", stage="fit",
                remedy="A cached likelihood must be bound to the current calibration.",
            )

    evaluations: dict[str, OmicsEvaluation] = {}
    likelihood_records: dict[str, LogProb] = {}
    for modality in modalities:
        modality_bundle = bundle.bundles[modality]
        calibrated = None
        if modality in simulation_map:
            raw_simulation = simulation_map[modality]
            if not isinstance(raw_simulation, Mapping):
                _fail(f"/simulations/{modality}", "mapping-based latent simulation", type(raw_simulation).__name__, stage="fit")
            _validate_simulation_provenance(bundle, modality, raw_simulation)
            calibrated = calibrate_observation_simulation(
                bundle.calibrations[modality], modality_bundle.binding.kernel, raw_simulation,
            )
        evaluated = evaluate_omics_constraints(
            _data_only_bundle(modality_bundle),
            prediction_map.get(modality),
            simulation=calibrated,
            likelihood=likelihood_map.get(modality),
            result=result_map.get(modality),
            data=data_map.get(modality),
        )
        evaluations[modality] = evaluated
        if evaluated.likelihood is not None:
            likelihood_records[modality] = evaluated.likelihood

    residuals = tuple(
        residual for modality in modalities for residual in evaluations[modality].report.residuals
    )
    report = ConstraintReport(residuals)
    ordered_likelihoods = tuple(likelihood_records[modality] for modality in modalities if modality in likelihood_records)
    contribution_ids = tuple(item.contribution_id for item in ordered_likelihoods)
    if len(set(contribution_ids)) != len(contribution_ids):
        _fail("/likelihoods", "unique conditional-likelihood contribution IDs", contribution_ids, code="E-REF-001", stage="fit")
    total_log_prob = math.fsum(item.total for item in ordered_likelihoods) if ordered_likelihoods else None
    scalar = objective(report, likelihood=total_log_prob, regularizers=regularizers)
    summary = FrozenMap({
        "source_problem_digest": bundle.source_problem.problem_digest,
        "problem_digest": bundle.problem.problem_digest,
        "model_digest": bundle.problem.model.model_digest,
        "modality_order": modalities,
        "likelihood_evaluation_count": sum(
            evaluations[modality].summary["likelihood_evaluation_count"] for modality in modalities
        ),
        "likelihood_route_count": len(ordered_likelihoods),
        "likelihood_contribution_ids": contribution_ids,
        "likelihood_terms": {
            modality: -likelihood_records[modality].total
            for modality in modalities if modality in likelihood_records
        },
        "soft_term_ids": tuple(scalar.soft_terms),
        "excluded_contribution_ids": scalar.excluded,
        "time_gate_reasons": {
            modality: evaluations[modality].summary["time_gate_reason"]
            for modality in modalities
        },
        "fit_ready": False,
        "identify_ready": False,
        "simulation_ready": False,
        "soft_differentiable_fit_ready": False,
        "disabled_claims": bundle.summary["disabled_claims"],
        "objective_total": scalar.total,
        "objective_likelihood_term": scalar.likelihood_term,
    })
    return JointOmicsEvaluation(report, evaluations, likelihood_records, scalar, summary)


__all__ = [
    "JointOmicsConstraintBundle",
    "JointOmicsEvaluation",
    "ObservationCalibration",
    "OmicsModalityInput",
    "calibrate_observation_simulation",
    "evaluate_joint_omics_constraints",
    "inject_joint_omics_constraints",
]
