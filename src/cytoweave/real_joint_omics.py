"""Joint observation route for real multi-modal omics on one assembled model.

The Stage E3 joint route is count-only: every modality must be a
:class:`~cytoweave.data.CountDataset` with an explicit concentration-to-count
calibration.  Real proteomics and metabolomics are continuous intensities, so
this module composes the two existing per-modality routes instead of extending
the E3 contract:

* a count modality uses :mod:`cytoweave.omics`;
* an intensity modality uses :mod:`cytoweave.intensity_omics`.

Every modality must attach to the same base ``ProblemSpec`` and declare the same
biological context; joining modalities from different contexts is refused.  Each
conditional likelihood enters the aggregate objective exactly once, and
``simulate / fit / identify`` stay closed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

from .constraints import ConstraintReport, ObjectiveReport, objective
from .data import CountDataset
from .errors import FrozenMap, contract_error
from .intensity_data import IntensityDataset
from .intensity_omics import (
    IntensityConstraintBundle,
    IntensityOmicsEvaluation,
    evaluate_intensity_omics_constraints,
    inject_intensity_omics_constraints,
)
from .observation import DataBinding, LogProb
from .pathway_omics import ObservationCalibration, calibrate_observation_simulation
from .omics import (
    OmicsConstraintBundle,
    OmicsEvaluation,
    evaluate_omics_constraints,
    inject_omics_constraints,
)
from .specs import ConstraintSpec, ProblemSpec, stable_digest, validate_problem


_COUNT_STATISTICS = ("mean", "variance", "zero_proportion")
_INTENSITY_STATISTICS = ("mean", "variance")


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


@dataclass(frozen=True)
class RealOmicsModalityInput:
    """One real modality's binding, dataset and statistic route."""

    modality: str
    binding: DataBinding
    dataset: CountDataset | IntensityDataset
    context_id: str
    statistics: tuple[str, ...] = ()
    reduce_axes: tuple[str, ...] | None = None
    hardness: str = "SOFT"
    weights: Any = 1.0
    scales: Any = 1.0
    tolerances: Any = 0.0
    prefix: str | None = None
    calibration: ObservationCalibration | None = None
    pairing: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "statistics", tuple(self.statistics))
        if self.reduce_axes is not None:
            object.__setattr__(self, "reduce_axes", tuple(self.reduce_axes))

    @property
    def is_intensity(self) -> bool:
        return isinstance(self.dataset, IntensityDataset)


@dataclass(frozen=True)
class RealJointOmicsBundle:
    """A joint problem plus independent per-modality constraint bundles."""

    source_problem: ProblemSpec
    problem: ProblemSpec
    bundles: Mapping[str, OmicsConstraintBundle | IntensityConstraintBundle]
    summary: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "bundles", FrozenMap(self.bundles))
        object.__setattr__(
            self, "summary", self.summary if isinstance(self.summary, FrozenMap) else FrozenMap(self.summary),
        )

    @property
    def modality_order(self) -> tuple[str, ...]:
        return tuple(self.summary["modality_order"])

    @property
    def constraint_ids(self) -> tuple[str, ...]:
        return tuple(self.summary["added_constraint_ids"])


@dataclass(frozen=True)
class RealJointOmicsEvaluation:
    """Joint objective with separate modality reports and likelihood records."""

    constraint_report: ConstraintReport
    modality_evaluations: Mapping[str, OmicsEvaluation | IntensityOmicsEvaluation]
    likelihoods: Mapping[str, LogProb]
    objective: ObjectiveReport
    summary: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "modality_evaluations", FrozenMap(self.modality_evaluations))
        object.__setattr__(self, "likelihoods", FrozenMap(self.likelihoods))
        object.__setattr__(
            self, "summary", self.summary if isinstance(self.summary, FrozenMap) else FrozenMap(self.summary),
        )

    @property
    def report(self) -> ConstraintReport:
        return self.constraint_report


def _context_provenance(item: RealOmicsModalityInput) -> None:
    """Refuse a context label that is not backed by the problem and the data design."""

    problem_context = item.binding.problem.context
    declared = problem_context.get("context_id") if isinstance(problem_context, Mapping) else None
    if declared != item.context_id:
        _fail(
            f"/modalities/{item.modality}/context_id",
            "a label equal to the bound problem context", {"declared": item.context_id, "problem": declared},
            code="E-CONTEXT-001",
            remedy="A modality label cannot override the context of the problem it is bound to.",
        )
    design = item.binding.observation_spec.design
    design_context = design.get("context_id") if isinstance(design, Mapping) else None
    if design_context != item.context_id:
        _fail(
            f"/modalities/{item.modality}/binding/observation_spec/design/context_id",
            item.context_id, design_context, code="E-CONTEXT-001",
            remedy="The data design must declare the same context as the modality.",
        )


def _pairing_alignment(left: RealOmicsModalityInput, right: RealOmicsModalityInput) -> None:
    """Verify the declared same-cell pairing against barcodes and cohort."""

    left_coordinates = dict(left.dataset.coordinates)
    right_coordinates = dict(right.dataset.coordinates)
    if "cell" not in left_coordinates or "cell" not in right_coordinates:
        _fail(
            "/modalities/pairing", "a cell axis in every paired modality",
            sorted(set(left_coordinates) | set(right_coordinates)), code="E-CONTEXT-001",
            remedy="Same-cell pairing requires explicit cell coordinates.",
        )
    if tuple(left_coordinates["cell"]) != tuple(right_coordinates["cell"]):
        _fail(
            "/modalities/pairing", "identical cell barcodes across paired modalities",
            {"left": len(left_coordinates["cell"]), "right": len(right_coordinates["cell"])},
            code="E-CONTEXT-001",
            remedy="A declared same-cell pairing must be backed by aligned barcodes.",
        )
    left_cohort = left.binding.observation_spec.design.get("cohort_id")
    right_cohort = right.binding.observation_spec.design.get("cohort_id")
    if not left_cohort or left_cohort != right_cohort:
        _fail(
            "/modalities/pairing", "one declared cohort_id across paired modalities",
            {"left": left_cohort, "right": right_cohort}, code="E-CONTEXT-001",
            remedy="Same-cell pairing requires the same declared cohort.",
        )


def _data_summary(item: RealOmicsModalityInput, bundle: Any) -> dict[str, Any]:
    dataset = item.dataset
    spec = item.binding.observation_spec
    readiness = dataset.readiness
    return {
        "modality": item.modality,
        "context_id": item.context_id,
        "observation_id": dataset.observation_id,
        "observation_spec_digest": item.binding.observation_spec_digest,
        "kernel_digest": stable_digest(item.binding.kernel),
        "likelihood_family": item.binding.kernel.likelihood_ref["family"],
        "state_refs": dataset.state_refs,
        "dataset_sha256": dataset.file_sha256,
        "data_axes": dataset.axes,
        "data_shape": dataset.shape,
        "data_semantics": dataset.semantics,
        "descriptive_statistics": dataset.descriptive_statistics,
        "sample_design": dataset.design,
        "time": dataset.time,
        "intended_claims": spec.intended_claims,
        "nonidentifiable_claims": spec.identifiability.get("nonidentifiable_claims", ()),
        "added_constraint_ids": bundle.constraint_ids,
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


def inject_real_joint_omics_constraints(
    modalities: Sequence[RealOmicsModalityInput],
) -> RealJointOmicsBundle:
    """Bind independent real modality routes to one unchanged latent core."""

    if isinstance(modalities, (str, bytes)) or not isinstance(modalities, Sequence) or not modalities:
        _fail("/modalities", "a non-empty ordered sequence of RealOmicsModalityInput", modalities)
    inputs = tuple(modalities)
    if any(not isinstance(item, RealOmicsModalityInput) for item in inputs):
        _fail("/modalities", "only RealOmicsModalityInput entries", [type(item).__name__ for item in inputs])
    names = tuple(item.modality for item in inputs)
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        _fail("/modalities", "unique non-empty modality names", names, code="E-REF-001")
    inputs = tuple(sorted(inputs, key=lambda item: item.modality))

    first = inputs[0]
    if not isinstance(first.binding, DataBinding) or not isinstance(
        first.dataset, (CountDataset, IntensityDataset),
    ):
        _fail("/modalities", "DataBinding and a loaded count or intensity dataset", first.modality)
    source = first.binding.problem

    contexts = {item.context_id for item in inputs}
    if any(not isinstance(item.context_id, str) or not item.context_id for item in inputs):
        _fail("/modalities/context_id", "a non-empty declared context per modality", sorted(contexts, key=str))
    if len(contexts) > 1:
        _fail(
            "/modalities/context_id", "one shared biological context", sorted(contexts),
            code="E-CONTEXT-001",
            remedy="Modalities from different contexts cannot be joined into one latent problem.",
        )

    pairings = {item.pairing for item in inputs}
    if len(pairings) > 1 or (pairings and None in pairings and len(pairings) > 1):
        _fail(
            "/modalities/pairing", "one pairing declaration across modalities", sorted(
                item for item in pairings if item is not None
            ), code="E-CONTEXT-001",
        )
    pairing = next(iter(pairings)) if pairings else None
    if pairing == "same_cells":
        for index, left in enumerate(inputs):
            for right in inputs[index + 1:]:
                _pairing_alignment(left, right)

    observation_ids: list[str] = []
    for item in inputs:
        _context_provenance(item)
        if not isinstance(item.binding, DataBinding) or not isinstance(
            item.dataset, (CountDataset, IntensityDataset),
        ):
            _fail(f"/modalities/{item.modality}", "DataBinding and a loaded dataset", item.modality)
        if item.binding.problem_digest != source.problem_digest or item.binding.model_digest != source.model_digest:
            _fail(
                f"/modalities/{item.modality}/binding",
                {"problem_digest": source.problem_digest, "model_digest": source.model_digest},
                {"problem_digest": item.binding.problem_digest, "model_digest": item.binding.model_digest},
                code="E-REF-001",
                remedy="All modalities must attach to the same base ProblemSpec before constraints are injected.",
            )
        observation_ids.append(item.binding.observation_id)
        allowed = _INTENSITY_STATISTICS if item.is_intensity else _COUNT_STATISTICS
        selected = item.statistics or allowed
        if any(statistic not in allowed for statistic in selected):
            _fail(
                f"/modalities/{item.modality}/statistics", f"a subset of {list(allowed)}", selected,
                code="E-REF-001",
            )
    if len(set(observation_ids)) != len(observation_ids):
        _fail("/modalities", "unique observation IDs across modalities", observation_ids, code="E-REF-001")

    bundles: dict[str, Any] = {}
    calibrations: dict[str, ObservationCalibration] = {}
    added: list[ConstraintSpec] = []
    for item in inputs:
        selected = item.statistics or (_INTENSITY_STATISTICS if item.is_intensity else _COUNT_STATISTICS)
        if item.is_intensity:
            if item.reduce_axes is None:
                _fail(
                    f"/modalities/{item.modality}/reduce_axes",
                    "an explicitly declared reduction axis for intensity panels", None,
                )
            bundle = inject_intensity_omics_constraints(
                item.binding, item.dataset,
                statistics=selected, reduce_axes=item.reduce_axes, hardness=item.hardness,
                weights=item.weights, scales=item.scales, tolerances=item.tolerances, prefix=item.prefix,
            )
        else:
            bundle = inject_omics_constraints(
                item.binding, item.dataset,
                statistics=selected, reduce_axes=item.reduce_axes, hardness=item.hardness,
                weights=item.weights, scales=item.scales, tolerances=item.tolerances, prefix=item.prefix,
            )
        bundles[item.modality] = bundle
        if item.calibration is not None:
            if item.is_intensity:
                _fail(
                    f"/modalities/{item.modality}/calibration",
                    "no concentration-to-count calibration for an intensity modality", item.calibration,
                )
            if item.calibration.state_refs != item.binding.kernel.state_refs:
                _fail(
                    f"/modalities/{item.modality}/calibration/state_refs",
                    item.binding.kernel.state_refs, item.calibration.state_refs, code="E-REF-001",
                )
            calibrations[item.modality] = item.calibration
        by_id = {constraint.id: constraint for constraint in bundle.problem.model.constraints}
        added.extend(by_id[constraint_id] for constraint_id in bundle.constraint_ids)

    original_ids = tuple(constraint.id for constraint in source.model.constraints)
    added_ids = tuple(constraint.id for constraint in added)
    duplicates = sorted({item for item in original_ids + added_ids if (original_ids + added_ids).count(item) > 1})
    if duplicates:
        _fail("/constraints", "unique inherited and modality constraint IDs", duplicates, code="E-REF-001")
    joint_model = source.model.updated(constraints=source.model.constraints + tuple(added))
    joint_problem = source.updated(model=joint_model)
    validate_problem(joint_problem).raise_on_error()
    if joint_problem.model.channels != source.model.channels or joint_problem.model.state_order != source.model.state_order:
        raise AssertionError("real joint omics injection must preserve latent states and reaction channels")

    disabled: list[str] = [
        "cross_modality_normalized_mse",
        "instrument_response_identification",
        "absolute_molecule_number",
        "absolute_concentration",
        "absolute_rate",
        "unique_dynamics",
        "reaction_flux_from_metabolite_intensity",
        "sample_axis_as_physical_time",
    ]
    for item in inputs:
        disabled.extend(item.dataset.readiness.disabled_claims)
    summary = FrozenMap({
        "source_problem_digest": source.problem_digest,
        "problem_digest": joint_problem.problem_digest,
        "source_model_digest": source.model_digest,
        "model_digest": joint_problem.model.model_digest,
        "context_id": first.context_id,
        "pairing": pairing,
        "pairing_evidence": (
            "declared same-cell pairing verified by identical cell barcodes and one cohort_id; "
            "the sum of independent conditional likelihoods is not itself pairing evidence"
            if pairing == "same_cells" else None
        ),
        "modality_order": tuple(item.modality for item in inputs),
        "observation_ids": tuple(observation_ids),
        "added_constraint_ids": added_ids,
        "declared_likelihood_contribution_ids": tuple(
            f"{item.binding.kernel.id}:conditional_{item.binding.kernel.likelihood_ref['family']}"
            for item in inputs
        ),
        "calibrations": FrozenMap(calibrations),
        "calibration_route": (
            "declared concentration-to-count-mean response applied to every supplied latent simulation "
            "before log_prob; the response is a declared hypothesis, not a calibrated quantity"
        ),
        "likelihood_route": "one independent log_prob per modality; additive joint objective.likelihood_term",
        "statistic_route": "independent per-modality statistic residuals; no second likelihood per modality",
        "data_summaries": {
            item.modality: _data_summary(item, bundles[item.modality]) for item in inputs
        },
        "reaction_channels_unchanged": True,
        "fit_ready": False,
        "identify_ready": False,
        "simulation_ready": False,
        "soft_differentiable_fit_ready": False,
        "disabled_claims": tuple(dict.fromkeys(disabled)),
    })
    return RealJointOmicsBundle(source, joint_problem, bundles, summary)


def _data_only_bundle(bundle: Any) -> Any:
    """Restrict one modality evaluation to the constraints it introduced.

    Inherited constraints stay in the full joint problem and need their own
    evidence; evaluating them once per modality would duplicate their
    contribution IDs in the aggregate report.
    """

    selected = set(bundle.constraint_ids)
    constraints = tuple(
        item for item in bundle.problem.model.constraints if item.id in selected
    )
    model = bundle.problem.model.updated(constraints=constraints)
    return type(bundle)(bundle.problem.updated(model=model), bundle.binding, bundle.dataset, bundle.summary)


def _modality_calibration(bundle: "RealJointOmicsBundle", modality: str) -> ObservationCalibration | None:
    calibrations = bundle.summary.get("calibrations")
    if isinstance(calibrations, Mapping):
        value = calibrations.get(modality)
        if isinstance(value, ObservationCalibration):
            return value
    return None


def _modality_mapping(value: Any, name: str, modalities: tuple[str, ...]) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping) or set(value) - set(modalities):
        _fail(
            f"/{name}", f"a mapping keyed by a subset of {modalities}",
            tuple(value) if isinstance(value, Mapping) else type(value).__name__,
            code="E-REF-001",
        )
    return dict(value)


def evaluate_real_joint_omics_constraints(
    bundle: RealJointOmicsBundle,
    predictions: Mapping[str, Any] | None = None,
    *,
    simulations: Mapping[str, Mapping[str, Any]] | None = None,
    likelihoods: Mapping[str, LogProb] | None = None,
    results: Mapping[str, Any] | None = None,
    data: Mapping[str, Mapping[str, Any]] | None = None,
    regularizers: Any = None,
) -> RealJointOmicsEvaluation:
    """Evaluate each real modality independently, then aggregate each route once."""

    if not isinstance(bundle, RealJointOmicsBundle):
        _fail("/bundle", "RealJointOmicsBundle", type(bundle).__name__)
    modalities = bundle.modality_order
    prediction_map = _modality_mapping(predictions, "predictions", modalities)
    simulation_map = _modality_mapping(simulations, "simulations", modalities)
    likelihood_map = _modality_mapping(likelihoods, "likelihoods", modalities)
    result_map = _modality_mapping(results, "results", modalities)
    data_map = _modality_mapping(data, "data", modalities)
    for modality in sorted(set(simulation_map) & set(likelihood_map)):
        calibration = _modality_calibration(bundle, modality)
        if calibration is None:
            continue
        cached = likelihood_map[modality]
        bound = cached.evidence.get("calibration_digest") if isinstance(cached.evidence, Mapping) else None
        if bound != calibration.calibration_digest:
            _fail(
                f"/likelihoods/{modality}/evidence/calibration_digest",
                calibration.calibration_digest, bound, code="E-REF-001",
                remedy="A cached likelihood must be bound to the current calibration.",
            )

    evaluations: dict[str, Any] = {}
    likelihood_records: dict[str, LogProb] = {}
    calibrated_modalities: list[str] = []
    for modality in modalities:
        modality_bundle = _data_only_bundle(bundle.bundles[modality])
        simulation = simulation_map.get(modality)
        if simulation is not None:
            calibration = _modality_calibration(bundle, modality)
            if calibration is not None:
                simulation = calibrate_observation_simulation(
                    calibration, modality_bundle.binding.kernel, simulation,
                )
                calibrated_modalities.append(modality)
        if isinstance(modality_bundle, IntensityConstraintBundle):
            evaluated = evaluate_intensity_omics_constraints(
                modality_bundle,
                prediction_map.get(modality),
                simulation=simulation,
                likelihood=likelihood_map.get(modality),
                result=result_map.get(modality),
                data=data_map.get(modality),
            )
        else:
            evaluated = evaluate_omics_constraints(
                modality_bundle,
                prediction_map.get(modality),
                simulation=simulation,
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
    ordered = tuple(likelihood_records[modality] for modality in modalities if modality in likelihood_records)
    contribution_ids = tuple(item.contribution_id for item in ordered)
    if len(set(contribution_ids)) != len(contribution_ids):
        _fail("/likelihoods", "unique conditional-likelihood contribution IDs", contribution_ids, code="E-REF-001")
    total_log_prob = math.fsum(item.total for item in ordered) if ordered else None
    scalar = objective(report, likelihood=total_log_prob, regularizers=regularizers)
    summary = FrozenMap({
        "source_problem_digest": bundle.source_problem.problem_digest,
        "problem_digest": bundle.problem.problem_digest,
        "model_digest": bundle.problem.model.model_digest,
        "context_id": bundle.summary["context_id"],
        "modality_order": modalities,
        "likelihood_evaluation_count": sum(
            evaluations[modality].summary["likelihood_evaluation_count"] for modality in modalities
        ),
        "likelihood_route_count": len(ordered),
        "likelihood_contribution_ids": contribution_ids,
        "calibrated_modalities": tuple(calibrated_modalities),
        "likelihood_terms": {
            modality: -likelihood_records[modality].total
            for modality in modalities if modality in likelihood_records
        },
        "soft_term_ids": tuple(scalar.soft_terms),
        "excluded_contribution_ids": scalar.excluded,
        "fit_ready": False,
        "identify_ready": False,
        "simulation_ready": False,
        "soft_differentiable_fit_ready": False,
        "disabled_claims": bundle.summary["disabled_claims"],
        "objective_total": scalar.total,
        "objective_likelihood_term": scalar.likelihood_term,
    })
    return RealJointOmicsEvaluation(report, evaluations, likelihood_records, scalar, summary)


__all__ = [
    "RealJointOmicsBundle",
    "RealJointOmicsEvaluation",
    "RealOmicsModalityInput",
    "evaluate_real_joint_omics_constraints",
    "inject_real_joint_omics_constraints",
]
