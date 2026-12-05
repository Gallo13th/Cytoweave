"""Stage F1 real proteomics and metabolomics binding examples.

Both cases declare a continuous-concentration latent model over a versioned
analyte panel and bind the real intensity table through the registered
lognormal instrument-response kernel.  The response factor, the log-scale
measurement noise and the detection limit are declared hypotheses or declared
processing metadata; none of them is identified from the same intensities.

Real intensities never become absolute concentrations, protein activity or
reaction fluxes here, and ``simulate / fit / identify`` stay closed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .errors import contract_error
from .intensity_data import IntensityDataset, load_intensity_data
from .intensity_source import (
    AnalyteEntityMapEntry,
    AnalyteEntityMapSpec,
    IntensityTableSnapshot,
    RealIntensityPanel,
    adapt_intensity_table,
    load_intensity_table_snapshot,
    read_intensity_table,
    write_intensity_npz,
)
from .lifecycle import bind_problem
from .observation import (
    DataBinding,
    attach_observation_data,
    bind_observation,
    lognormal_intensity_kernel,
)
from .specs import (
    EntitySpec,
    ModelSpec,
    ObservationKernel,
    ObservationSpec,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    StateInitial,
    VariableSpec,
)


#: Claims no real intensity panel may declare in F1.
INTENSITY_ALLOWED_CLAIMS: tuple[str, ...] = ("distribution_fit",)

#: Mandatory non-identifiable claims shared by both intensity modalities.
INTENSITY_NONIDENTIFIABLE: tuple[str, ...] = (
    "unique_dynamics",
    "absolute_rate",
    "individual_trajectory",
    "absolute_concentration",
    "instrument_response",
    "reaction_flux",
)

#: Additional mandatory non-identifiable claims per modality.
PROTEOME_NONIDENTIFIABLE: tuple[str, ...] = INTENSITY_NONIDENTIFIABLE + (
    "protein_abundance_from_mrna",
    "protein_activity",
)

METABOLOME_NONIDENTIFIABLE: tuple[str, ...] = INTENSITY_NONIDENTIFIABLE + (
    "flux_from_static_concentration",
)

#: Declared hypotheses for the instrument response; not identified from data.
DECLARED_RESPONSE_SCALE = 1.0e6
DECLARED_SIGMA = 0.3


@dataclass(frozen=True)
class RealIntensityExample:
    """Verified real intensity snapshot, adapted panel and validated binding."""

    snapshot: IntensityTableSnapshot
    entity_map: AnalyteEntityMapSpec
    panel: RealIntensityPanel
    kernel: ObservationKernel
    problem: ProblemSpec
    binding: DataBinding
    dataset: IntensityDataset
    dataset_ref: Mapping[str, Any]
    path: Path

    @property
    def state_refs(self) -> tuple[str, ...]:
        return self.panel.state_refs

    @property
    def readiness(self) -> Mapping[str, Any]:
        report = self.dataset.readiness
        return {
            "observation_binding_ready": report.observation_binding_ready,
            "simulation_ready": report.simulation_ready,
            "fit_ready": report.fit_ready,
            "identify_ready": report.identify_ready,
            "time_kind": report.time_kind,
            "n_time_slices": report.n_time_slices,
            "scope": report.scope,
        }


def validate_intensity_declarations(
    *,
    intended_claims: Sequence[str],
    nonidentifiable_claims: Sequence[str],
    mandatory_nonidentifiable: Sequence[str],
    identifiable_parameter_refs: Sequence[str] = (),
    response_parameters: Sequence[str] = ("response_scale", "sigma", "detection_limit"),
    time: Mapping[str, Any] | None = None,
    design: Mapping[str, Any] | None = None,
) -> None:
    """Enforce the F1 declaration policy the generic kernel does not check."""

    def fail(path: str, expected: Any, actual: Any, code: str, remedy: str = "") -> None:
        raise contract_error(code, path, expected, actual, stage="claim", blocking_scope="claim", remedy=remedy)

    intended = tuple(intended_claims)
    if not intended:
        fail("/intended_claims", "at least one declared intended claim", intended, "E-CLAIM-001")
    disallowed = sorted(set(intended) - set(INTENSITY_ALLOWED_CLAIMS))
    if disallowed:
        fail(
            "/intended_claims", f"only {list(INTENSITY_ALLOWED_CLAIMS)} for a real intensity panel",
            disallowed, "E-CLAIM-001",
            remedy="Distribution-level claims only; concentrations, fluxes and dynamics stay non-identifiable.",
        )
    missing = sorted(set(mandatory_nonidentifiable) - set(nonidentifiable_claims))
    if missing:
        fail(
            "/identifiability/nonidentifiable_claims", "every mandatory non-identifiable claim declared",
            missing, "E-CLAIM-001",
        )
    identified = sorted(set(identifiable_parameter_refs) & set(response_parameters))
    if identified:
        fail(
            "/identifiability/identifiable_parameter_refs",
            "no instrument-response parameter identified from the same intensities", identified, "E-CLAIM-001",
            remedy="Response factor, noise and detection limit require independent calibration or processing metadata.",
        )
    if time is not None:
        kind = time.get("kind")
        if kind == "untimed":
            valid_time = time.get("values_ref") is None
        elif kind == "physical":
            values = time.get("values")
            valid_time = time.get("values_ref") == "time" and bool(time.get("unit")) and bool(time.get("origin"))
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
                valid_time = False
            else:
                try:
                    numeric = tuple(float(item) for item in values)
                except (TypeError, ValueError):
                    valid_time = False
                else:
                    valid_time = valid_time and all(np.isfinite(numeric)) and all(
                        later > earlier for earlier, later in zip(numeric, numeric[1:])
                    )
        else:
            valid_time = False
        if not valid_time:
            fail(
                "/coordinates/time",
                "untimed values_ref=None, or a finite increasing physical time axis with unit and origin",
                dict(time), "E-TIME-001",
                remedy="Physical time requires explicit numeric source labels; replicates and pseudotime are not implicit time axes.",
            )
    if design is not None and design.get("batch_key") == design.get("context_key"):
        fail(
            "/design", "distinct batch and context keys", dict(design), "E-SCHEMA-001",
            remedy="Technical batch and biological context are not one covariate.",
        )


def entity_map_from_snapshot(
    snapshot: IntensityTableSnapshot,
    *,
    entity_type: str,
    map_version: str,
    compartment: str = "cytosol",
    gene_mapping_version: str | None = None,
) -> AnalyteEntityMapSpec:
    """Build a versioned entity map from the snapshot's declared panel metadata."""

    if not snapshot.panel:
        raise contract_error(
            "E-REF-001", "/snapshot.json/panel", "declared panel metadata", snapshot.panel,
            stage="schema", blocking_scope="schema",
            remedy="Analyte identity, protein-group members and gene names must be declared by the snapshot.",
        )
    entries = []
    for item in snapshot.panel:
        analyte_id = item["analyte_id"]
        members = tuple(item.get("protein_group_members", ()) or ())
        gene_refs = tuple(item.get("gene_names", ()) or ())
        entries.append(AnalyteEntityMapEntry(
            analyte_id=analyte_id,
            analyte_name=item.get("analyte_name", analyte_id),
            entity_id=analyte_id,
            entity_type=entity_type,
            compartment=compartment,
            group_members=members if entity_type == "protein" else (),
            gene_refs=gene_refs,
            modification_state="unmodified",
        ))
    return AnalyteEntityMapSpec(
        map_version=map_version,
        entries=tuple(entries),
        gene_mapping_version=gene_mapping_version,
    )


def declared_concentration_model(
    state_refs: Sequence[str],
    names: Sequence[str],
    *,
    entity_type: str,
) -> ModelSpec:
    """Declare continuous concentration states with unbound reaction structure."""

    refs = tuple(state_refs)
    entities = tuple(
        EntitySpec(ref, entity_type, name=name, compartment="cytosol", metadata={"external_ids": {"source": ref}})
        for ref, name in zip(refs, names)
    )
    variables = tuple(
        VariableSpec(ref, ref, "state", "intensity_core", (), (), "mM", "nonnegative_real")
        for ref in refs
    )
    channels = []
    for ref, name in zip(refs, names):
        channels.append(ReactionSpec(
            f"production_{name}", {}, {ref: 1}, {"type": "registered", "version": "1"},
            evidence="declared structure only; no rate law or parameter is identified",
            provenance=({"source": "Stage F1 declaration", "version": "1"},),
        ))
        channels.append(ReactionSpec(
            f"degradation_{name}", {ref: 1}, {}, {"type": "registered", "version": "1"},
            evidence="declared structure only; no rate law or parameter is identified",
            provenance=({"source": "Stage F1 declaration", "version": "1"},),
        ))
    return ModelSpec(
        entities=entities,
        variables=variables,
        parameters=(ParameterSpec("response_scale", "1/mM", "positive", bounds=(0.0, None)),),
        channels=tuple(channels),
        state_order=refs,
        channel_order=tuple(item.id for item in channels),
        provenance=({
            "operation": "declared_concentration_model",
            "stage": "F1",
            "claim_policy": "structure only; kinetics, initial condition and instrument response are unbound hypotheses",
        },),
    )


def _observation_spec(
    problem: ProblemSpec,
    kernel: ObservationKernel,
    dataset_ref: Mapping[str, Any],
    entity_map: AnalyteEntityMapSpec,
    snapshot: IntensityTableSnapshot,
    *,
    observation_id: str,
    modality: str,
    semantics: str,
    entity_label: str,
    intended_claims: Sequence[str],
    nonidentifiable_claims: Sequence[str],
    time: Mapping[str, Any] | None = None,
    source_sample_ids: Sequence[str] = (),
) -> ObservationSpec:
    declaration = {"kind": "untimed", "values_ref": None, "unit": None, "origin": None} if time is None else dict(time)
    physical = declaration["kind"] == "physical"
    public_time = {key: value for key, value in declaration.items() if key != "values"}
    independence = (
        "cross-sectional source samples at declared physical times; no individual trajectory is claimed"
        if physical else "one untimed intensity panel; no physical time or trajectory is claimed"
    )
    return ObservationSpec(
        spec_version="1.0.0",
        observation_id=observation_id,
        modality=modality,
        dataset_ref=dataset_ref,
        entity_map={
            "map_version": entity_map.map_version,
            "gene_mapping_version": entity_map.gene_mapping_version,
            "entities": tuple(
                {
                    "entity_id": entry.entity_id,
                    "entity_type": entry.entity_type,
                    "compartment": entry.compartment,
                    "external_ids": {
                        "source_analyte": entry.analyte_id,
                        "group_members": list(entry.group_members),
                        "gene_refs": list(entry.gene_refs),
                    },
                    "modification_state": entry.modification_state,
                }
                for entry in entity_map.entries
            ),
        },
        observed_variables=(
            {
                "name": f"{observation_id}_values",
                "values_ref": "values",
                "data_type": "float",
                "support": "positive_real",
                "unit": kernel.observed_unit,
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
                    "support": "nonnegative_real",
                    "volume_ref": None,
                }
                for ref in kernel.state_refs
            ),
            "physical_decoder_ref": None,
        },
        coordinates={
            "sample_key": "time" if physical else "sample",
            "entity_axis": "analyte",
            "entity_label": entity_label,
            "time": public_time,
        },
        design={
            "context_key": "biological_context",
            "batch_key": "processing_batch",
            "sample_manifest_ref": f"{snapshot.snapshot_id}-sample-manifest-v1",
            "independence": independence,
            **({"source_sample_ids": tuple(source_sample_ids)} if physical else {}),
        },
        observation_operator={
            "kernel_ref": kernel.id,
            "operator_type": "instrument_response",
            "expression_ref": "lognormal_intensity_response:1.0",
            "parameters": {
                "response_scale": "declared hypothesis",
                "sigma": "declared log-scale measurement noise",
                "detection_limit": kernel.operator_ref.get("detection_limit"),
                "calibration_refs": dict(snapshot.calibration_refs),
            },
            "map_from_state_to_observation": "I = response_scale * C * exp(eps), eps ~ Normal(0, sigma^2)",
        },
        likelihood={
            "family": "lognormal",
            "support": "positive_real",
            "dispersion_semantics": "declared log-scale measurement noise; not identified from the panel",
            "parameter_refs": {"sigma": "sigma"},
            "independence_assumptions": ("state_element",),
        },
        intended_claims=tuple(intended_claims),
        identifiability={
            "assumptions": (
                "declared_instrument_response_hypothesis",
                "no_absolute_calibration",
                "conditional_independence_per_state_element",
            ),
            "identifiable_parameter_refs": (),
            "nonidentifiable_claims": tuple(nonidentifiable_claims),
        },
        validation={
            "compile_policy_ref": "stage-f1-real-intensity-policy-v1",
            "runtime_tests": (),
            "random_seed_policy": {"algorithm": "PCG64", "stream": "unused_without_simulation"},
            "model_digest": problem.model_digest,
        },
    )


def real_intensity_case(
    snapshot_directory: str | Path,
    work_directory: str | Path,
    *,
    entity_type: str,
    semantics: str,
    modality: str,
    observation_id: str,
    entity_label: str,
    panel_id: str,
    map_version: str,
    gene_mapping_version: str | None = None,
    analytes: Sequence[str] | None = None,
    sample_selection: Sequence[str] | None = None,
    response_scale: float = DECLARED_RESPONSE_SCALE,
    sigma: float = DECLARED_SIGMA,
    expected_digests: Mapping[str, str] | None = None,
    intended_claims: Sequence[str] = INTENSITY_ALLOWED_CLAIMS,
    nonidentifiable_claims: Sequence[str] | None = None,
    time: Mapping[str, Any] | None = None,
) -> RealIntensityExample:
    """Adapt a verified real intensity table and bind it as an observation."""

    mandatory = PROTEOME_NONIDENTIFIABLE if entity_type == "protein" else METABOLOME_NONIDENTIFIABLE
    declared_nonidentifiable = mandatory if nonidentifiable_claims is None else tuple(nonidentifiable_claims)
    declaration = (
        {"kind": "untimed", "values_ref": None, "unit": None, "origin": None}
        if time is None else dict(time)
    )
    validate_intensity_declarations(
        intended_claims=intended_claims,
        nonidentifiable_claims=declared_nonidentifiable,
        mandatory_nonidentifiable=mandatory,
        identifiable_parameter_refs=(),
        time=declaration,
        design={"batch_key": "processing_batch", "context_key": "biological_context"},
    )

    directory = Path(snapshot_directory)
    snapshot = load_intensity_table_snapshot(directory, expected_digests=expected_digests)
    table = read_intensity_table(directory, snapshot)
    entity_map = entity_map_from_snapshot(
        snapshot, entity_type=entity_type, map_version=map_version,
        gene_mapping_version=gene_mapping_version,
    )
    selected = tuple(analytes) if analytes is not None else table.analyte_ids
    panel = adapt_intensity_table(
        table, entity_map, selected, sample_selection=sample_selection,
        panel_id=panel_id, semantics=semantics,
    )
    physical = declaration["kind"] == "physical"
    physical_times = tuple(declaration["values"]) if physical else None
    path = Path(work_directory) / f"{panel.panel_id}.npz"
    dataset_ref = write_intensity_npz(
        panel, path, entity_label=entity_label, physical_times=physical_times,
    )

    model = declared_concentration_model(panel.state_refs, panel.analyte_names, entity_type=entity_type)
    sample_axis = "time" if physical else "sample"
    kernel = lognormal_intensity_kernel(
        observation_id, panel.state_refs, response_scale, sigma,
        observed_axes=(sample_axis, "analyte"),
        observed_unit=panel.unit,
        response_unit="1/mM",
        detection_limit=panel.detection_limit,
    )
    model = bind_observation(model, kernel)
    grid = tuple(float(item) for item in declaration["values"]) if physical else (0.0, 1.0)
    problem = bind_problem(
        model,
        {"response_scale": float(response_scale)},
        StateInitial({ref: 1.0 for ref in panel.state_refs}),
        time_span=(grid[0], grid[-1]),
        boundary={},
        inputs={},
        context={"context_id": snapshot.snapshot_id, "modality": modality},
        scheduled_events=(),
        approximations=(),
        output_grid=grid,
    )
    spec = _observation_spec(
        problem, kernel, dataset_ref, entity_map, snapshot,
        observation_id=observation_id,
        modality=modality,
        semantics=semantics,
        entity_label=entity_label,
        intended_claims=intended_claims,
        nonidentifiable_claims=declared_nonidentifiable,
        time=declaration,
        source_sample_ids=panel.sample_ids,
    )
    validate_intensity_declarations(
        intended_claims=spec.intended_claims,
        nonidentifiable_claims=spec.identifiability["nonidentifiable_claims"],
        mandatory_nonidentifiable=mandatory,
        identifiable_parameter_refs=spec.identifiability["identifiable_parameter_refs"],
        time=declaration,
        design=spec.design,
    )
    binding = attach_observation_data(problem, spec)
    dataset = load_intensity_data(binding, path)
    return RealIntensityExample(
        snapshot=snapshot,
        entity_map=entity_map,
        panel=panel,
        kernel=kernel,
        problem=problem,
        binding=binding,
        dataset=dataset,
        dataset_ref=dataset_ref,
        path=path,
    )


def real_proteome_case(
    snapshot_directory: str | Path,
    work_directory: str | Path,
    **kwargs: Any,
) -> RealIntensityExample:
    """Bind the fixed PRIDE PXD006847 LFQ proteome subset."""

    return real_intensity_case(
        snapshot_directory, work_directory,
        entity_type="protein",
        semantics="protein_intensity",
        modality="proteomics",
        observation_id="real_proteome_lfq",
        entity_label="pxd006847_protein_panel",
        panel_id="pxd006847-proteome-panel",
        map_version="pxd006847-protein-map-v1",
        gene_mapping_version="pxd006847-maxquant-gene-names-v1",
        **kwargs,
    )


def real_metabolome_case(
    snapshot_directory: str | Path,
    work_directory: str | Path,
    **kwargs: Any,
) -> RealIntensityExample:
    """Bind the fixed PLOS Biology LC-MS metabolome subset."""

    return real_intensity_case(
        snapshot_directory, work_directory,
        entity_type="metabolite",
        semantics="metabolite_relative_intensity",
        modality="metabolomics",
        observation_id="real_metabolome_peak_area",
        entity_label="plos_biology_metabolite_panel",
        panel_id="plos-biology-metabolome-panel",
        map_version="plos-biology-metabolite-map-v1",
        **kwargs,
    )


def real_metabolome_time_case(
    snapshot_directory: str | Path,
    work_directory: str | Path,
    *,
    expected_digests: Mapping[str, str] | None = None,
    analytes: Sequence[str] | None = None,
    intended_claims: Sequence[str] = INTENSITY_ALLOWED_CLAIMS,
    nonidentifiable_claims: Sequence[str] | None = None,
) -> RealIntensityExample:
    """Bind the declared 6h/24h/38h cross-sectional metabolite time series."""

    snapshot = load_intensity_table_snapshot(snapshot_directory, expected_digests=expected_digests)
    declaration = snapshot.subset_rule.get("time")
    if not isinstance(declaration, Mapping) or declaration.get("kind") != "physical":
        raise contract_error(
            "E-TIME-001", "/snapshot/subset_rule/time",
            "an explicit physical-time declaration with source sample IDs", declaration,
            stage="claim", blocking_scope="claim",
        )
    return real_intensity_case(
        snapshot_directory, work_directory,
        entity_type="metabolite",
        semantics="metabolite_relative_intensity",
        modality="metabolomics",
        observation_id="real_metabolome_physical_time_peak_area",
        entity_label="plos_biology_metabolite_time_panel",
        panel_id="plos-biology-metabolome-time-panel",
        map_version="plos-biology-metabolite-time-map-v1",
        analytes=analytes,
        sample_selection=tuple(declaration.get("sample_ids", ())),
        expected_digests=expected_digests,
        intended_claims=intended_claims,
        nonidentifiable_claims=nonidentifiable_claims,
        time=declaration,
    )


__all__ = [
    "DECLARED_RESPONSE_SCALE",
    "DECLARED_SIGMA",
    "INTENSITY_ALLOWED_CLAIMS",
    "INTENSITY_NONIDENTIFIABLE",
    "METABOLOME_NONIDENTIFIABLE",
    "PROTEOME_NONIDENTIFIABLE",
    "RealIntensityExample",
    "declared_concentration_model",
    "entity_map_from_snapshot",
    "real_intensity_case",
    "real_metabolome_case",
    "real_metabolome_time_case",
    "real_proteome_case",
    "validate_intensity_declarations",
]
