"""Synthetic Stage E3 three-modality observation of the E1 latent system.

The files and numerical values are deterministic contract fixtures, not real
omics.  Transcript UMI counts, protein spectral counts and metabolite ion counts
are separate conditional observation models.  In particular, ion counts are not
reaction fluxes and spectral counts are not transcript counts.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .constraints import fpe_number_density_residual
from .lifecycle import bind_problem
from .observation import (
    attach_observation_data,
    bind_observation,
    negative_binomial_count_kernel,
    observe,
    poisson_count_kernel,
)
from .data import load_count_data
from .pathway_assembly import assemble_pathways
from .pathway_e1_examples import expression_metabolic_plan, full_parameters
from .pathway_omics import (
    JointOmicsConstraintBundle,
    ObservationCalibration,
    OmicsModalityInput,
    calibrate_observation_simulation,
    inject_joint_omics_constraints,
)
from .specs import ObservationKernel, ProblemSpec, StateInitial


M_REF = "gene_expression:M"
E_REF = "gene_expression:E"
A_REF = "metabolic_conversion:A"
B_REF = "metabolic_conversion:B"


@dataclass(frozen=True)
class SyntheticJointOmicsExample:
    """Reusable aligned evidence for local contract tests and notebooks."""

    bundle: JointOmicsConstraintBundle
    inputs: tuple[OmicsModalityInput, ...]
    simulations: Mapping[str, Mapping[str, Any]]
    predictions: Mapping[str, Any]
    files: Mapping[str, Path]

    @property
    def problem(self) -> ProblemSpec:
        return self.bundle.problem


def _calibrations() -> dict[str, ObservationCalibration]:
    declarations = (
        ("transcriptomics", "transcript-effective-volume-v1", (M_REF,), (20.0,), "synthetic UMI detection volume"),
        ("proteomics", "protein-spectral-response-v1", (E_REF,), (10.0,), "synthetic spectral-count response"),
        ("metabolomics", "metabolite-ion-response-v1", (A_REF, B_REF), (5.0, 5.0), "synthetic ion-count response"),
    )
    result = {}
    for modality, calibration_id, refs, scales, statement in declarations:
        result[modality] = ObservationCalibration(
            calibration_id=calibration_id,
            version="1",
            state_refs=refs,
            input_unit="mM",
            output_unit="molecule",
            response_unit="molecule/mM",
            response_scales=dict(zip(refs, scales)),
            evidence={
                "evidence_level": "synthetic_contract_only",
                "statement": statement,
                "identifiable_from_joint_snapshot": False,
                "physical_decoder": "mu = response_scale * concentration",
            },
        )
    return result


def _time_declaration(kind: str) -> dict[str, Any]:
    if kind == "untimed":
        return {"kind": "untimed", "values_ref": None, "unit": None, "origin": None}
    if kind == "physical":
        return {"kind": "physical", "values_ref": "sample", "unit": "hour", "origin": "synthetic_start"}
    if kind == "pseudotime":
        return {
            "kind": "pseudotime",
            "values_ref": "sample",
            "unit": None,
            "origin": None,
            "pseudotime_model_ref": "synthetic-pseudotime-v1",
            "algorithm": "synthetic_ordering",
            "input_modality": "joint_synthetic_counts",
            "direction": "forward",
            "version": "1",
        }
    raise ValueError("time_kind must be untimed, physical, or pseudotime")


def _observation_spec(
    problem: ProblemSpec,
    kernel: ObservationKernel,
    calibration: ObservationCalibration,
    *,
    modality: str,
    semantics: str,
    entity_label: str,
    dataset_ref: Mapping[str, Any],
    time_kind: str,
):
    from .specs import ObservationSpec

    return ObservationSpec(
        spec_version="1.0.0",
        observation_id=kernel.id,
        modality=modality,
        dataset_ref=dataset_ref,
        entity_map={
            "map_version": "synthetic-E3-entity-map-v1",
            "entities": tuple(
                {
                    "entity_id": ref,
                    "entity_type": "mRNA" if ref == M_REF else "protein" if ref == E_REF else "metabolite",
                    "compartment": "cytosol",
                    "external_ids": {"synthetic": ref},
                }
                for ref in kernel.state_refs
            ),
        },
        observed_variables=(
            {
                "name": f"{kernel.id}_values",
                "values_ref": "values",
                "data_type": "integer",
                "support": "nonnegative_integer",
                "unit": "molecule",
                "semantics": semantics,
                "axes": kernel.observed_axes,
            },
        ),
        state={
            "dynamic_layers": ("ODE",),
            "variables": tuple(
                {
                    "state_id": ref,
                    "entity_id": ref,
                    "semantics": "continuous_concentration_latent_state",
                    "unit": "mM",
                    # Mean-count kernels accept a nonnegative real latent mean;
                    # binomial thinning's integer-only support is not declared.
                    "support": None,
                    "volume_ref": calibration.calibration_id,
                }
                for ref in kernel.state_refs
            ),
            "physical_decoder_ref": calibration.calibration_id,
        },
        coordinates={
            "sample_key": "sample",
            "entity_axis": "entity",
            "entity_label": entity_label,
            "time": _time_declaration(time_kind),
        },
        design={
            "context_key": "synthetic_context",
            "batch_key": "synthetic_batch",
            "sample_manifest_ref": "synthetic-E3-sample-manifest-v1",
            "independence": "modality-specific synthetic samples; no cell-axis trajectory claim",
        },
        observation_operator={
            "kernel_ref": kernel.id,
            "operator_type": "calibrated_conditional_count_mean",
            "expression_ref": dict(kernel.operator_ref),
            "parameters": {
                "calibration_ref": calibration.calibration_id,
                "kernel_scale": kernel.operator_ref.get("scale", 1.0),
            },
            "map_from_state_to_observation": "explicit ObservationCalibration before conditional count kernel",
        },
        likelihood={
            "family": kernel.likelihood_ref["family"],
            "support": "nonnegative_integer",
            "dispersion_semantics": "synthetic observation overdispersion" if kernel.likelihood_ref["family"] == "negative_binomial" else "not_applicable",
            "parameter_refs": {
                key: key for key in ("dispersion",) if key in kernel.likelihood_ref
            },
            "independence_assumptions": ("state_element", "conditional_modality_independence"),
        },
        intended_claims=("distribution_fit",),
        identifiability={
            "assumptions": ("known_fixed_synthetic_response", "conditional_modality_independence"),
            "identifiable_parameter_refs": (),
            "nonidentifiable_claims": (
                "unique_dynamics",
                "absolute_rate",
                "absolute_molecule_number",
                "instrument_response",
                "reaction_flux",
            ),
        },
        validation={
            "compile_policy_ref": "synthetic-E3-policy-v1",
            "runtime_tests": (),
            "random_seed_policy": {"algorithm": "PCG64", "stream": "independent_observation"},
            "model_digest": problem.model_digest,
        },
    )


def _write_observed_npz(
    path: Path,
    sample: Any,
    *,
    semantics: str,
    entity_label: str,
    time_kind: str,
) -> str:
    coordinates = dict(sample.coordinates)
    arrays: dict[str, Any] = {
        "values": np.asarray(sample.values, dtype=np.int64),
        "axes": np.asarray(sample.axes),
        "missing_mask": np.zeros(sample.values.shape, dtype=bool),
        "unit": np.asarray("molecule"),
        "semantics": np.asarray(semantics),
    }
    for axis in sample.axes:
        if axis == "entity":
            coordinate = np.asarray([entity_label])
        else:
            coordinate = np.asarray(coordinates[axis])
        arrays[f"coordinate__{axis}"] = coordinate
    np.savez(path, **arrays)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic_joint_omics_case(
    directory: str | Path,
    *,
    time_kind: str = "untimed",
    n_samples: int = 4,
    fpe_for_transcriptome: bool = False,
) -> SyntheticJointOmicsExample:
    """Create one reproducible E1 + three-observation synthetic contract case."""

    _time_declaration(time_kind)  # validate before writing any files
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)

    kernels = {
        "transcriptomics": poisson_count_kernel(
            "transcriptome_umi", (M_REF,), observed_axes=("sample", "entity"),
        ),
        "proteomics": negative_binomial_count_kernel(
            "proteome_spectral", (E_REF,), dispersion=0.1, observed_axes=("sample", "entity"),
        ),
        "metabolomics": poisson_count_kernel(
            "metabolome_ion", (A_REF, B_REF), observed_axes=("sample", "entity"),
        ),
    }
    model = assemble_pathways(expression_metabolic_plan()).model
    for modality in ("transcriptomics", "proteomics", "metabolomics"):
        model = bind_observation(model, kernels[modality])
    problem = bind_problem(
        model,
        full_parameters(),
        StateInitial({M_REF: 0.5, E_REF: 1.0, A_REF: 2.0, B_REF: 1.0}),
        time_span=(0.0, 1.0),
        boundary={},
        inputs={},
        context={"context_id": "synthetic-E3"},
        scheduled_events=(),
        approximations=(),
        output_grid=(0.0, 1.0),
    )

    calibrations = _calibrations()
    if time_kind == "untimed":
        sample_coordinates: np.ndarray = np.asarray([f"sample_{index}" for index in range(n_samples)])
    else:
        sample_coordinates = np.linspace(0.0, 1.0, n_samples)
    latent = {
        "transcriptomics": {M_REF: np.linspace(0.2, 1.4, n_samples)[:, None]},
        "proteomics": {E_REF: np.linspace(0.5, 2.0, n_samples)[:, None]},
        "metabolomics": {
            A_REF: np.linspace(3.0, 1.0, n_samples)[:, None],
            B_REF: np.linspace(1.0, 3.0, n_samples)[:, None],
        },
    }
    labels = {"transcriptomics": "M", "proteomics": "E", "metabolomics": "A_and_B"}
    semantics = {
        "transcriptomics": "UMI_count",
        "proteomics": "spectral_count",
        "metabolomics": "ion_count",
    }
    simulations: dict[str, Mapping[str, Any]] = {}
    inputs: list[OmicsModalityInput] = []
    predictions: dict[str, Any] = {}
    files: dict[str, Path] = {}

    for index, modality in enumerate(("transcriptomics", "proteomics", "metabolomics")):
        kernel = kernels[modality]
        simulation = {
            "states": latent[modality],
            "axes": ("sample", "entity"),
            "coordinates": {"sample": sample_coordinates, "entity": (labels[modality],)},
            "units": {ref: "mM" for ref in kernel.state_refs},
            "model_digest": problem.model_digest,
            "problem_digest": problem.problem_digest,
        }
        simulations[modality] = simulation
        calibrated = calibrate_observation_simulation(calibrations[modality], kernel, simulation)
        sample = observe(kernel, calibrated, None, 20261203 + index)
        path = root / f"{modality}.npz"
        digest = _write_observed_npz(
            path, sample, semantics=semantics[modality], entity_label=labels[modality], time_kind=time_kind,
        )
        files[modality] = path
        dataset_ref = {
            "uri": path.resolve().as_uri(),
            "sha256": digest,
            "media_type": "application/x-npz",
        }
        spec = _observation_spec(
            problem,
            kernel,
            calibrations[modality],
            modality=modality,
            semantics=semantics[modality],
            entity_label=labels[modality],
            dataset_ref=dataset_ref,
            time_kind=time_kind,
        )
        binding = attach_observation_data(problem, spec)
        dataset = load_count_data(binding, path)
        predictions[modality] = {
            "counts": {
                "values": dataset.values,
                "axes": dataset.axes,
                "coordinates": dict(dataset.coordinates),
                "missing_mask": dataset.missing_mask,
            }
        }
        fpe = None
        if fpe_for_transcriptome and modality == "transcriptomics":
            fpe = fpe_number_density_residual("transcriptome_snapshot_fpe", hardness="TEST")
        inputs.append(OmicsModalityInput(
            modality=modality,
            binding=binding,
            dataset=dataset,
            calibration=calibrations[modality],
            statistics=("mean", "variance", "zero_proportion"),
            reduce_axes=("sample",),
            fpe_constraint=fpe,
        ))

    bundle = inject_joint_omics_constraints(inputs)
    return SyntheticJointOmicsExample(bundle, tuple(inputs), simulations, predictions, files)


def synthetic_fpe_evidence() -> dict[str, Any]:
    """Arrays deliberately insufficient to override an omics time-role gate."""

    grid = np.linspace(-1.0, 1.0, 5)
    density = np.ones((2, 5))
    zeros = np.zeros_like(density)
    return {
        "density": density,
        "grid": grid,
        "time_derivatives": zeros,
        "drift": zeros,
        "diffusion": zeros,
        "source_rate": zeros,
        "nonlocal_rate": zeros,
        "measure": "number_density",
    }


__all__ = [
    "A_REF",
    "B_REF",
    "E_REF",
    "M_REF",
    "SyntheticJointOmicsExample",
    "synthetic_fpe_evidence",
    "synthetic_joint_omics_case",
]
