"""Stage E real-omics demonstration: real pathway modules with real data.

Three declared contexts are demonstrated, each with its own assembled model and
its own real observations:

* **human PBMC** — a real Reactome module (``R-HSA-373746``, SEMA4D interacts with
  CD45) plus a declared transcription module; real 10x ``pbmc_1k_protein_v3``
  gene-expression counts and antibody-derived tag counts from the *same cells*
  form a same-context joint observation;
* **human HeLa** — two real Reactome modules (``R-HSA-5691167`` and
  ``R-HSA-5227009``) with real PRIDE PXD006847 LFQ protein intensities;
* **Anopheles gambiae embryo** — a declared metabolite module with real PLOS
  Biology LC-MS peak areas from the *Anopheles gambiae* malaria vector (NCBI
  taxon ``7165``); this is the same source as Stage E/F, not *Drosophila*.

Joining modalities across contexts is refused.  Every response scale, noise
level, kinetic parameter and initial value is a declared hypothesis: nothing is
fitted, simulated or identified, and ``simulate / fit / identify`` stay closed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import warnings

from .data import CountDataset, load_count_data
from .intensity_data import IntensityDataset, load_intensity_data
from .intensity_examples import (
    METABOLOME_NONIDENTIFIABLE,
    PROTEOME_NONIDENTIFIABLE,
    validate_intensity_declarations,
)
from .intensity_source import (
    AnalyteEntityMapEntry,
    AnalyteEntityMapSpec,
    adapt_intensity_table,
    load_intensity_table_snapshot,
    read_intensity_table,
    write_intensity_npz,
)
from .lifecycle import bind_problem
from .observation import (
    attach_observation_data,
    bind_observation,
    lognormal_intensity_kernel,
    negative_binomial_count_kernel,
    poisson_count_kernel,
)
from .pathway import (
    AssemblyResult,
    ContextProfile,
    EvidenceRecord,
    FocusSpec,
    ModuleSelection,
    PathwayModuleSpec,
    plan_assembly,
    unknown_ref,
)
from .pathway_assembly import assemble_pathways
from .pathway_omics import ObservationCalibration
from .pathway_source import (
    EntityMapEntry,
    EntityMapSpec,
    KineticOverlay,
    adapt_reactome_snapshot,
    load_reactome_snapshot,
)
from .rates import RateDAG, mass_action, mul, parameter, state
from .real_joint_omics import (
    RealJointOmicsBundle,
    RealJointOmicsEvaluation,
    RealOmicsModalityInput,
    evaluate_real_joint_omics_constraints,
    inject_real_joint_omics_constraints,
)
import numpy as np

from .specs import (
    EntitySpec,
    ModelBlock,
    ModelSpec,
    ObservationKernel,
    ObservationSpec,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    StateInitial,
    VariableSpec,
)
from .transcriptome_examples import (
    REAL_TRANSCRIPTOME_NONIDENTIFIABLE,
    validate_real_transcriptome_declarations,
)
from .transcriptome_source import (
    GeneEntityMapEntry,
    GeneEntityMapSpec,
    adapt_10x_snapshot,
    load_10x_snapshot,
    read_10x_matrix,
    write_panel_npz,
)


# ---------------------------------------------------------------------------
# Declared contexts and fixed sources

PBMC_CONTEXT_ID = "human-pbmc-10x-pbmc-1k-protein-v3"
HELA_CONTEXT_ID = "human-hela-pride-pxd006847"
ANOPHELES_CONTEXT_ID = "anopheles-gambiae-embryo-plos-biology-3002960"

ANOPHELES_ORGANISM = "Anopheles gambiae"
"""Data organism of the PLOS Biology metabolite peak areas (malaria vector)."""

ANOPHELES_TAXON_ID = 7165
"""NCBI taxon ID of *Anopheles gambiae*."""

ANOPHELES_ORGANISM_REF: Mapping[str, Any] = {
    "id": "taxon:7165",
    "scientific_name": ANOPHELES_ORGANISM,
}
"""Context organism reference used by the Anopheles gambiae demo assembly."""

#: DEPRECATED compatibility alias.  The PLOS Biology data are *Anopheles
#: gambiae*, not *Drosophila*; use :data:`ANOPHELES_CONTEXT_ID`.
DROSOPHILA_CONTEXT_ID = ANOPHELES_CONTEXT_ID

PBMC_SNAPSHOT_DIGEST = "040cfd941a886dae3aab387dc63ddb694ccfa1f1954dca6fb9b868573a044de8"
HELA_CUL1_SNAPSHOT_DIGEST = "edf6a36a3a9f2193e45de0bfbb162b8f3480c35edb55abf845c0dbc3e3d9ccfb"
HELA_ABCF1_SNAPSHOT_DIGEST = "f5d99b49f8d38fd6c591c97983152d861293600b72b44e18b9efc7dd72be89a9"

#: Declared gene-to-Ensembl mapping (Ensembl release 116, cross-checked against
#: the 10x GRCh38 feature reference used by the snapshot).
PBMC_GENES: tuple[tuple[str, str], ...] = (
    ("ENSG00000081237", "PTPRC"),
    ("ENSG00000187764", "SEMA4D"),
)

#: Declared antibody-feature to target mapping for the ADT modality.
PBMC_ADT_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("CD45RA", "CD45RA_TotalSeqB", "P08575"),
)

#: Declared response hypotheses; none is identified from the same data.
PBMC_TRANSCRIPT_RESPONSE = 20.0
PBMC_ADT_RESPONSE = 5.0
PBMC_TRANSCRIPT_DISPERSION = 0.1
HELA_RESPONSE_SCALE = 1.0e6
HELA_SIGMA = 0.3
ANOPHELES_RESPONSE_SCALE = 1.0e6
ANOPHELES_SIGMA = 0.3

#: DEPRECATED compatibility aliases; the species label was wrong.
DROSOPHILA_RESPONSE_SCALE = ANOPHELES_RESPONSE_SCALE
DROSOPHILA_SIGMA = ANOPHELES_SIGMA

#: Mandatory non-identifiable claims for the count modalities of this demo.
PBMC_COUNT_NONIDENTIFIABLE: tuple[str, ...] = REAL_TRANSCRIPTOME_NONIDENTIFIABLE + (
    "absolute_concentration",
    "instrument_response",
    "surface_protein_copy_number",
)


def _fixture(name: str) -> Path:
    return Path(__file__).resolve().parents[2] / "tests" / "fixtures" / name


def _dag(nodes: Sequence[Any], output: str, role: str) -> RateDAG:
    return RateDAG(tuple(nodes), output, metadata={"data_role": role})


# ---------------------------------------------------------------------------
# Real Reactome modules (E2 adapter) and declared modules


def pbmc_reactome_module() -> PathwayModuleSpec:
    """Real Reactome structure for SEMA4D interacting with CD45 (PTPRC)."""

    snapshot = load_reactome_snapshot(
        _fixture("reactome_pbmc_cd45_sema4d_release98.json"),
        expected_release="98",
        expected_digest=PBMC_SNAPSHOT_DIGEST,
    )
    entity_map = EntityMapSpec(
        "reactome-pbmc-cd45-sema4d-identity-v1", "98",
        (
            EntityMapEntry("R-HSA-197931", "R-HSA-197931.2", "uniprot:P08575"),
            EntityMapEntry("R-HSA-197744", "R-HSA-197744.1", "uniprot:Q92854"),
            EntityMapEntry("R-HSA-373689", "R-HSA-373689.1", "reactome:R-HSA-373689"),
        ),
    )
    overlay = KineticOverlay(
        overlay_id="pbmc-cd45-sema4d-synthetic-mass-action-v1",
        reaction_id="R-HSA-373746",
        reaction_version="R-HSA-373746.2",
        rate_dag=mass_action(
            "binding_rate",
            {"R-HSA-197931": 1, "R-HSA-197744": 1},
            "k_bind",
            form="power_law",
            unit="mM/s",
            metadata={"data_role": "synthetic_kinetic_overlay_not_reactome"},
        ),
        parameters=(ParameterSpec("k_bind", "1/(mM*s)", "nonnegative", trainable=True, bounds=(0.0, None)),),
        evidence=EvidenceRecord(
            "pbmc-cd45-sema4d-synthetic-kinetic-overlay-v1",
            "Cytoweave Stage E real-omics demonstration",
            "1",
            "synthetic_kinetic_assumption",
            statement="A continuous second-order law used only to make the module executable; no measured rate is claimed.",
        ),
        assumption="Continuous well-mixed power-law mass action for demonstration only.",
    )
    return adapt_reactome_snapshot(
        snapshot,
        module_id="pbmc_cd45_sema4d",
        module_version="1.0.0",
        entity_map=entity_map,
        kinetic_overlays=(overlay,),
        variable_unit="mM",
        owner="pbmc_surface_core",
    ).module


def hela_reactome_modules() -> tuple[PathwayModuleSpec, PathwayModuleSpec]:
    """Two real Reactome modules for the HeLa proteome context."""

    cul1_snapshot = load_reactome_snapshot(
        _fixture("reactome_cul1_skp1_fbxl5_release98.json"),
        expected_release="98",
        expected_digest=HELA_CUL1_SNAPSHOT_DIGEST,
    )
    cul1_map = EntityMapSpec(
        "reactome-cul1-skp1-fbxl5-identity-v1", "98",
        (
            EntityMapEntry("R-HSA-174230", "R-HSA-174230.1", "uniprot:Q13616"),
            EntityMapEntry("R-HSA-391295", "R-HSA-391295.1", "uniprot:Q9UKA1"),
            EntityMapEntry("R-HSA-174150", "R-HSA-174150.1", "uniprot:P63208"),
            EntityMapEntry("R-HSA-5691178", "R-HSA-5691178.1", "reactome:R-HSA-5691178"),
        ),
    )
    cul1_overlay = KineticOverlay(
        overlay_id="cul1-skp1-fbxl5-synthetic-mass-action-v1",
        reaction_id="R-HSA-5691167",
        reaction_version="R-HSA-5691167.2",
        rate_dag=mass_action(
            "binding_rate",
            {"R-HSA-174230": 1, "R-HSA-391295": 1, "R-HSA-174150": 1},
            "k_bind",
            form="power_law",
            unit="mM/s",
            metadata={"data_role": "synthetic_kinetic_overlay_not_reactome"},
        ),
        parameters=(ParameterSpec("k_bind", "1/(mM^2*s)", "nonnegative", trainable=True, bounds=(0.0, None)),),
        evidence=EvidenceRecord(
            "cul1-skp1-fbxl5-synthetic-kinetic-overlay-v1",
            "Cytoweave Stage E real-omics demonstration",
            "1",
            "synthetic_kinetic_assumption",
            statement="A continuous third-order law used only to make the module executable; no measured rate is claimed.",
        ),
        assumption="Continuous well-mixed power-law mass action for demonstration only.",
    )
    cul1 = adapt_reactome_snapshot(
        cul1_snapshot,
        module_id="cul1_skp1_fbxl5_binding",
        module_version="1.0.0",
        entity_map=cul1_map,
        kinetic_overlays=(cul1_overlay,),
        variable_unit="mM",
        owner="cul1_binding_core",
    ).module

    abcf1_snapshot = load_reactome_snapshot(
        _fixture("reactome_abcf1_eif2_release98.json"),
        expected_release="98",
        expected_digest=HELA_ABCF1_SNAPSHOT_DIGEST,
    )
    abcf1_map = EntityMapSpec(
        "reactome-abcf1-eif2-identity-v1", "98",
        (
            EntityMapEntry("R-HSA-5216139", "R-HSA-5216139.1", "uniprot:Q8NE71"),
            EntityMapEntry("R-HSA-72515", "R-HSA-72515.1", "reactome:R-HSA-72515"),
            EntityMapEntry("R-HSA-5226905", "R-HSA-5226905.1", "reactome:R-HSA-5226905"),
        ),
    )
    abcf1_overlay = KineticOverlay(
        overlay_id="abcf1-eif2-synthetic-mass-action-v1",
        reaction_id="R-HSA-5227009",
        reaction_version="R-HSA-5227009.2",
        rate_dag=mass_action(
            "binding_rate",
            {"R-HSA-5216139": 1, "R-HSA-72515": 1},
            "k_bind",
            form="power_law",
            unit="mM/s",
            metadata={"data_role": "synthetic_kinetic_overlay_not_reactome"},
        ),
        parameters=(ParameterSpec("k_bind", "1/(mM*s)", "nonnegative", trainable=True, bounds=(0.0, None)),),
        evidence=EvidenceRecord(
            "abcf1-eif2-synthetic-kinetic-overlay-v1",
            "Cytoweave Stage E real-omics demonstration",
            "1",
            "synthetic_kinetic_assumption",
            statement="A continuous second-order law used only to make the module executable; no measured rate is claimed.",
        ),
        assumption="Continuous well-mixed power-law mass action for demonstration only.",
    )
    abcf1 = adapt_reactome_snapshot(
        abcf1_snapshot,
        module_id="abcf1_eif2_binding",
        module_version="1.0.0",
        entity_map=abcf1_map,
        kinetic_overlays=(abcf1_overlay,),
        variable_unit="mM",
        owner="abcf1_binding_core",
    ).module
    return cul1, abcf1


def declared_transcription_module(
    genes: Sequence[tuple[str, str]],
    *,
    module_id: str = "declared_transcription",
    owner: str = "declared_transcription_core",
) -> PathwayModuleSpec:
    """Declare mRNA concentration states with unbound, declared kinetics."""

    refs = tuple(gene for gene, _ in genes)
    entities = tuple(
        EntitySpec(gene, "mRNA", name=symbol, compartment="cytosol",
                   metadata={"external_ids": {"ensembl": gene, "symbol": symbol}})
        for gene, symbol in genes
    )
    variables = tuple(
        VariableSpec(gene, gene, "state", owner, (), (), "mM", "nonnegative_real")
        for gene in refs
    )
    channels = []
    for gene, symbol in genes:
        channels.append(ReactionSpec(
            f"transcription_{symbol}", {}, {gene: 1},
            _dag((parameter("k_tx", "k_tx", domain="nonnegative", unit="mM/s"),), "k_tx",
                 "declared_transcription_hypothesis"),
            evidence="declared structure only; no rate law or parameter is identified",
            provenance=({"source": "Stage E real demo declaration", "version": "1"},),
        ))
        channels.append(ReactionSpec(
            f"degradation_{symbol}", {gene: 1}, {},
            _dag((
                state(gene, gene, domain="nonnegative", unit="mM"),
                parameter("k_deg", "k_deg", domain="nonnegative", unit="1/s"),
                mul("rate", gene, "k_deg", unit="mM/s"),
            ), "rate", "declared_transcription_hypothesis"),
            evidence="declared structure only; no rate law or parameter is identified",
            provenance=({"source": "Stage E real demo declaration", "version": "1"},),
        ))
    model = ModelSpec(
        blocks=(ModelBlock(
            owner, variables=refs, contributions=tuple(item.id for item in channels),
        ),),
        entities=entities,
        variables=variables,
        parameters=(
            ParameterSpec("k_tx", "mM/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("k_deg", "1/s", "nonnegative", bounds=(0.0, None)),
        ),
        channels=tuple(channels),
        state_order=refs,
        channel_order=tuple(item.id for item in channels),
        provenance=({
            "operation": "declared_transcription_module",
            "claim_policy": "structure only; kinetics and initial values are declared hypotheses",
        },),
    )
    return PathwayModuleSpec(
        "1.0", module_id, "1.0.0", "gene_regulation", model,
        entity_map_ref={
            "version": f"{module_id}-entity-map-v1",
            "pathway_refs": ({"id": module_id},),
        },
        evidence=(EvidenceRecord(
            f"{module_id}-declared-evidence",
            "Cytoweave Stage E real-omics demonstration",
            "1",
            "declared_contract_structure",
            statement="mRNA states declared so that real counts can attach; no database evidence is claimed.",
        ),),
        validation={
            "status": "declared_contract_structure",
            "equation_form": "continuous_concentration",
            "kinetics": "declared hypotheses only; no measured rate is claimed",
        },
        provenance=({"provenance_id": f"{module_id}-source", "source": "Stage E real demo", "version": "1"},),
    )


def declared_metabolite_module(
    analytes: Sequence[tuple[str, str]],
    *,
    module_id: str = "declared_metabolite",
    owner: str = "declared_metabolite_core",
) -> PathwayModuleSpec:
    """Declare metabolite concentration states with unbound, declared kinetics."""

    refs = tuple(analyte for analyte, _ in analytes)
    entities = tuple(
        EntitySpec(analyte, "metabolite", name=name, compartment="cytosol",
                   metadata={"external_ids": {"source_name": name}})
        for analyte, name in analytes
    )
    variables = tuple(
        VariableSpec(analyte, analyte, "state", owner, (), (), "mM", "nonnegative_real")
        for analyte in refs
    )
    channels = []
    for analyte, name in analytes:
        channels.append(ReactionSpec(
            f"production_{name}", {}, {analyte: 1},
            _dag((parameter("k_in", "k_in", domain="nonnegative", unit="mM/s"),), "k_in",
                 "declared_metabolite_hypothesis"),
            evidence="declared structure only; no rate law or parameter is identified",
            provenance=({"source": "Stage E real demo declaration", "version": "1"},),
        ))
        channels.append(ReactionSpec(
            f"clearance_{name}", {analyte: 1}, {},
            _dag((
                state(analyte, analyte, domain="nonnegative", unit="mM"),
                parameter("k_out", "k_out", domain="nonnegative", unit="1/s"),
                mul("rate", analyte, "k_out", unit="mM/s"),
            ), "rate", "declared_metabolite_hypothesis"),
            evidence="declared structure only; no rate law or parameter is identified",
            provenance=({"source": "Stage E real demo declaration", "version": "1"},),
        ))
    model = ModelSpec(
        blocks=(ModelBlock(
            owner, variables=refs, contributions=tuple(item.id for item in channels),
        ),),
        entities=entities,
        variables=variables,
        parameters=(
            ParameterSpec("k_in", "mM/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("k_out", "1/s", "nonnegative", bounds=(0.0, None)),
        ),
        channels=tuple(channels),
        state_order=refs,
        channel_order=tuple(item.id for item in channels),
        provenance=({
            "operation": "declared_metabolite_module",
            "claim_policy": "structure only; kinetics and initial values are declared hypotheses",
        },),
    )
    return PathwayModuleSpec(
        "1.0", module_id, "1.0.0", "metabolism", model,
        entity_map_ref={
            "version": f"{module_id}-entity-map-v1",
            "pathway_refs": ({"id": module_id},),
        },
        evidence=(EvidenceRecord(
            f"{module_id}-declared-evidence",
            "Cytoweave Stage E real-omics demonstration",
            "1",
            "declared_contract_structure",
            statement="Metabolite states declared so that real peak areas can attach; no database evidence is claimed.",
        ),),
        validation={
            "status": "declared_contract_structure",
            "equation_form": "continuous_concentration",
            "kinetics": "declared hypotheses only; no measured rate is claimed",
        },
        provenance=({"provenance_id": f"{module_id}-source", "source": "Stage E real demo", "version": "1"},),
    )


# ---------------------------------------------------------------------------
# Assemblies


def _context(
    context_id: str,
    cell_type: str,
    tissue: str,
    culture: str,
    organism_ref: Mapping[str, Any],
) -> ContextProfile:
    return ContextProfile(
        context_id,
        dict(organism_ref),
        {"id": cell_type},
        {"id": tissue},
        unknown_ref("developmental stage is outside this demonstration"),
        unknown_ref("disease state is outside this demonstration"),
        {"id": culture},
        compartments=({"id": "cytosol"}, {"id": "plasma_membrane"}),
        provenance=({"provenance_id": f"{context_id}-context", "source": "Stage E real demo", "version": "1"},),
    )


def pbmc_assembly() -> AssemblyResult:
    """Assemble the real CD45/SEMA4D module with a declared transcription module."""

    modules = (
        pbmc_reactome_module(),
        declared_transcription_module(PBMC_GENES),
    )
    plan = plan_assembly(
        modules=modules,
        context=_context(
            PBMC_CONTEXT_ID, "peripheral_blood_mononuclear_cell", "blood", "defined_medium",
            {"id": "homo_sapiens"},
        ),
        focus=FocusSpec(
            "stage-e-real-pbmc-focus",
            pathway_refs=({"id": "pbmc_cd45_sema4d"}, {"id": "declared_transcription"}),
            dynamic_layers=("ODE",),
            time_regime="transient",
            space_regime="well_mixed",
            intended_claims=("claim.stage_e_real_omics_demo",),
        ),
        selections=(
            ModuleSelection("pbmc_cd45_sema4d", "1.0.0"),
            ModuleSelection("declared_transcription", "1.0.0"),
        ),
        plan_id="stage-e-real-pbmc",
    )
    return assemble_pathways(plan)


def hela_assembly() -> AssemblyResult:
    """Assemble two real Reactome modules for the HeLa proteome context."""

    modules = hela_reactome_modules()
    plan = plan_assembly(
        modules=modules,
        context=_context(
            HELA_CONTEXT_ID, "hela_cell_line", "cell_line", "defined_medium",
            {"id": "homo_sapiens"},
        ),
        focus=FocusSpec(
            "stage-e-real-hela-focus",
            pathway_refs=({"id": "cul1_skp1_fbxl5_binding"}, {"id": "abcf1_eif2_binding"}),
            dynamic_layers=("ODE",),
            time_regime="transient",
            space_regime="well_mixed",
            intended_claims=("claim.stage_e_real_omics_demo",),
        ),
        selections=(
            ModuleSelection("cul1_skp1_fbxl5_binding", "1.0.0"),
            ModuleSelection("abcf1_eif2_binding", "1.0.0"),
        ),
        plan_id="stage-e-real-hela",
    )
    return assemble_pathways(plan)


def anopheles_assembly() -> AssemblyResult:
    """Assemble the declared metabolite module for the Anopheles gambiae context.

    The module is *declared* (no database structure), so the real peak areas are
    attached to a species-neutral observation layer; no *Drosophila* structure
    enters this binding.
    """

    module = declared_metabolite_module((("creatinine", "Creatinine"),))
    plan = plan_assembly(
        modules=(module,),
        context=_context(
            ANOPHELES_CONTEXT_ID, "embryo", "embryo", "defined_medium",
            ANOPHELES_ORGANISM_REF,
        ),
        focus=FocusSpec(
            "stage-e-real-anopheles-focus",
            pathway_refs=({"id": "declared_metabolite"},),
            dynamic_layers=("ODE",),
            time_regime="transient",
            space_regime="well_mixed",
            intended_claims=("claim.stage_e_real_omics_demo",),
        ),
        selections=(ModuleSelection("declared_metabolite", "1.0.0"),),
        plan_id="stage-e-real-anopheles",
    )
    return assemble_pathways(plan)


def drosophila_assembly() -> AssemblyResult:
    """DEPRECATED: use :func:`anopheles_assembly`.

    The PLOS Biology data are *Anopheles gambiae*, not *Drosophila*.
    """

    warnings.warn(
        "drosophila_assembly() is deprecated because the PLOS Biology data are "
        "Anopheles gambiae, not Drosophila; use anopheles_assembly() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return anopheles_assembly()


def _base_problem(
    assembly: AssemblyResult,
    kernels: Sequence[ObservationKernel],
    context_id: str,
) -> ProblemSpec:
    """Bind every declared kernel to one shared base problem."""

    model = assembly.model
    for kernel in kernels:
        model = bind_observation(model, kernel)
    return bind_problem(
        model,
        _declared_parameters(model),
        _declared_initial(model),
        time_span=(0.0, 1.0),
        boundary={},
        inputs={},
        context={"context_id": context_id},
        scheduled_events=(),
        approximations=(),
        output_grid=(0.0, 1.0),
    )


def _declared_parameters(model: ModelSpec) -> dict[str, float]:
    """Declared placeholder values so a ProblemSpec exists; nothing is fitted."""

    return {item.id: 0.1 for item in model.parameters}


def _declared_initial(model: ModelSpec) -> StateInitial:
    return StateInitial({ref: 1.0 for ref in model.state_order})


def _count_observation_spec(
    problem: ProblemSpec,
    kernel: ObservationKernel,
    dataset_ref: Mapping[str, Any],
    calibration: ObservationCalibration,
    *,
    observation_id: str,
    modality: str,
    semantics: str,
    entity_label: str,
    entity_map_entries: Sequence[Mapping[str, Any]],
    nonidentifiable_claims: Sequence[str],
) -> ObservationSpec:
    coordinates: dict[str, Any] = {
        "sample_key": "sample",
        "entity_axis": "gene" if modality == "scrna_seq" else "analyte",
        "entity_label": entity_label,
        "time": {"kind": "untimed", "values_ref": None, "unit": None, "origin": None},
    }
    if modality == "scrna_seq":
        coordinates["cell_key"] = "cell"
    return ObservationSpec(
        spec_version="1.0.0",
        observation_id=observation_id,
        modality=modality,
        dataset_ref=dataset_ref,
        entity_map={
            "map_version": calibration.calibration_id + "-entity-map",
            "entities": tuple(entity_map_entries),
        },
        observed_variables=(
            {
                "name": f"{observation_id}_values",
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
                    "support": None,
                    "volume_ref": calibration.calibration_id,
                }
                for ref in kernel.state_refs
            ),
            "physical_decoder_ref": calibration.calibration_id,
        },
        coordinates=coordinates,
        design={
            "context_key": "biological_context",
            "batch_key": "library_batch",
            "sample_manifest_ref": f"{observation_id}-sample-manifest-v1",
            "context_id": PBMC_CONTEXT_ID,
            "cohort_id": f"{PBMC_CONTEXT_ID}-cohort",
            "independence": "one untimed snapshot; no cell-axis trajectory or physical time is claimed",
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
            "dispersion_semantics": (
                "declared observation overdispersion" if kernel.likelihood_ref["family"] == "negative_binomial"
                else "not_applicable"
            ),
            "parameter_refs": {
                key: key for key in ("dispersion",) if key in kernel.likelihood_ref
            },
            "independence_assumptions": ("state_element", "conditional_modality_independence"),
        },
        intended_claims=("distribution_fit",),
        identifiability={
            "assumptions": (
                "declared_response_hypothesis",
                "no_external_calibration",
                "conditional_modality_independence",
            ),
            "identifiable_parameter_refs": (),
            "nonidentifiable_claims": tuple(nonidentifiable_claims),
        },
        validation={
            "compile_policy_ref": "stage-e-real-demo-policy-v1",
            "runtime_tests": (),
            "random_seed_policy": {"algorithm": "PCG64", "stream": "unused_without_simulation"},
            "model_digest": problem.model_digest,
        },
    )


def _intensity_observation_spec(
    problem: ProblemSpec,
    kernel: ObservationKernel,
    dataset_ref: Mapping[str, Any],
    *,
    context_id: str,
    observation_id: str,
    modality: str,
    semantics: str,
    entity_label: str,
    entity_map_entries: Sequence[Mapping[str, Any]],
    calibration_refs: Mapping[str, Any],
    nonidentifiable_claims: Sequence[str],
) -> ObservationSpec:
    return ObservationSpec(
        spec_version="1.0.0",
        observation_id=observation_id,
        modality=modality,
        dataset_ref=dataset_ref,
        entity_map={
            "map_version": f"{observation_id}-entity-map-v1",
            "entities": tuple(entity_map_entries),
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
            "sample_key": "sample",
            "entity_axis": "analyte",
            "entity_label": entity_label,
            "time": {"kind": "untimed", "values_ref": None, "unit": None, "origin": None},
        },
        design={
            "context_key": "biological_context",
            "batch_key": "processing_batch",
            "sample_manifest_ref": f"{observation_id}-sample-manifest-v1",
            "context_id": context_id,
            "independence": "one untimed intensity panel; no physical time or trajectory is claimed",
        },
        observation_operator={
            "kernel_ref": kernel.id,
            "operator_type": "instrument_response",
            "expression_ref": "lognormal_intensity_response:1.0",
            "parameters": {
                "response_scale": "declared hypothesis",
                "sigma": "declared log-scale measurement noise",
                "detection_limit": kernel.operator_ref.get("detection_limit"),
                "calibration_refs": dict(calibration_refs),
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
        intended_claims=("distribution_fit",),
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
            "compile_policy_ref": "stage-e-real-demo-policy-v1",
            "runtime_tests": (),
            "random_seed_policy": {"algorithm": "PCG64", "stream": "unused_without_simulation"},
            "model_digest": problem.model_digest,
        },
    )


# ---------------------------------------------------------------------------
# Real modality inputs


@dataclass(frozen=True)
class RealDemoCase:
    """One assembled real-data demonstration with its bundle and evaluation."""

    context_id: str
    assembly: AssemblyResult
    inputs: tuple[RealOmicsModalityInput, ...]
    bundle: RealJointOmicsBundle
    evaluation: RealJointOmicsEvaluation
    datasets: Mapping[str, CountDataset | IntensityDataset]

    @property
    def readiness(self) -> Mapping[str, Any]:
        return {
            "model_ready": self.assembly.report.readiness["model_ready"],
            "simulation_ready": self.evaluation.summary["simulation_ready"],
            "fit_ready": self.evaluation.summary["fit_ready"],
            "identify_ready": self.evaluation.summary["identify_ready"],
        }


def _pbmc_count_input(
    problem: ProblemSpec,
    workdir: Path,
    *,
    modality: str,
    spec_modality: str,
    observation_id: str,
    snapshot_dir: Path,
    state_refs: tuple[str, ...],
    entity_entries: Sequence[Mapping[str, Any]],
    entity_map: GeneEntityMapSpec,
    panel_features: Sequence[str],
    response_scale: float,
    semantics: str,
    entity_label: str,
    kernel: ObservationKernel,
) -> tuple[RealOmicsModalityInput, CountDataset]:
    snapshot = load_10x_snapshot(snapshot_dir)
    matrix = read_10x_matrix(snapshot_dir, snapshot)
    panel = adapt_10x_snapshot(matrix, entity_map, panel_features, panel_id=f"{observation_id}-panel")
    path = workdir / f"{observation_id}.npz"
    dataset_ref = write_panel_npz(
        panel, path, entity_label=entity_label, semantics=semantics,
        entity_axis=kernel.observed_axes[-1],
    )

    calibration = ObservationCalibration(
        calibration_id=f"{observation_id}-declared-response",
        version="1",
        state_refs=state_refs,
        input_unit="mM",
        output_unit="molecule",
        response_unit="molecule/mM",
        response_scales={ref: response_scale for ref in state_refs},
        evidence={
            "evidence_level": "declared_hypothesis_not_identified",
            "statement": "Declared response used only to make the count kernel executable; it is not calibrated.",
            "identifiable_from_panel": False,
        },
    )
    validate_real_transcriptome_declarations(
        intended_claims=("distribution_fit",),
        nonidentifiable_claims=PBMC_COUNT_NONIDENTIFIABLE,
        identifiable_parameter_refs=(),
        time={"kind": "untimed", "values_ref": None},
        design={"batch_key": "library_batch", "context_key": "biological_context"},
    )

    spec = _count_observation_spec(
        problem, kernel, dataset_ref, calibration,
        observation_id=observation_id,
        modality=spec_modality,
        semantics=semantics,
        entity_label=entity_label,
        entity_map_entries=entity_entries,
        nonidentifiable_claims=PBMC_COUNT_NONIDENTIFIABLE,
    )
    binding = attach_observation_data(problem, spec)
    dataset = load_count_data(binding, path)
    return (
        RealOmicsModalityInput(
            modality=modality,
            binding=binding,
            dataset=dataset,
            context_id=PBMC_CONTEXT_ID,
            statistics=("mean", "variance", "zero_proportion"),
            reduce_axes=("cell",),
            calibration=calibration,
            pairing="same_cells",
        ),
        dataset,
    )


def pbmc_joint_case(work_directory: str | Path) -> RealDemoCase:
    """Same-cell, same-context joint observation of real counts."""

    workdir = Path(work_directory)
    workdir.mkdir(parents=True, exist_ok=True)
    assembly = pbmc_assembly()

    transcript_refs = tuple(f"declared_transcription:{gene}" for gene, _ in PBMC_GENES)
    transcript_map = GeneEntityMapSpec(
        "stage-e-real-pbmc-transcript-map-v1",
        tuple(
            GeneEntityMapEntry(
                ensembl_id=gene, symbol=symbol,
                entity_id=f"declared_transcription:{gene}", entity_type="mRNA",
            )
            for gene, symbol in PBMC_GENES
        ),
    )
    transcript_kernel = negative_binomial_count_kernel(
        "pbmc_transcriptome_umi", transcript_refs,
        dispersion=PBMC_TRANSCRIPT_DISPERSION, observed_axes=("cell", "gene"),
    )
    adt_refs = ("pbmc_cd45_sema4d:R-HSA-197931",)
    adt_kernel = poisson_count_kernel(
        "pbmc_surface_adt", adt_refs, observed_axes=("cell", "analyte"),
    )
    problem = _base_problem(assembly, (transcript_kernel, adt_kernel), PBMC_CONTEXT_ID)

    transcript_input, transcript_dataset = _pbmc_count_input(
        problem, workdir,
        modality="transcriptomics",
        spec_modality="scrna_seq",
        observation_id="pbmc_transcriptome_umi",
        snapshot_dir=_fixture("pbmc_1k_protein_v3_gex_subset"),
        state_refs=transcript_refs,
        entity_entries=tuple(
            {
                "entity_id": f"declared_transcription:{gene}",
                "entity_type": "mRNA",
                "compartment": "cytosol",
                "external_ids": {"ensembl": gene, "symbol": symbol},
            }
            for gene, symbol in PBMC_GENES
        ),
        entity_map=transcript_map,
        panel_features=tuple(gene for gene, _ in PBMC_GENES),
        response_scale=PBMC_TRANSCRIPT_RESPONSE,
        semantics="UMI_count",
        entity_label="pbmc_gene_panel",
        kernel=transcript_kernel,
    )

    adt_map = GeneEntityMapSpec(
        "stage-e-real-pbmc-adt-map-v1",
        tuple(
            GeneEntityMapEntry(
                ensembl_id=feature_id, symbol=feature_name,
                entity_id="pbmc_cd45_sema4d:R-HSA-197931", entity_type="surface_protein",
            )
            for feature_id, feature_name, _target in PBMC_ADT_TARGETS
        ),
    )
    adt_input, adt_dataset = _pbmc_count_input(
        problem, workdir,
        modality="surface_proteomics",
        spec_modality="proteomics",
        observation_id="pbmc_surface_adt",
        snapshot_dir=_fixture("pbmc_1k_protein_v3_adt_subset"),
        state_refs=adt_refs,
        entity_entries=tuple(
            {
                "entity_id": "pbmc_cd45_sema4d:R-HSA-197931",
                "entity_type": "surface_protein",
                "compartment": "plasma_membrane",
                "external_ids": {
                    "feature_id": feature_id,
                    "feature_name": feature_name,
                    "target_accession": target,
                },
                "mapping_evidence": "declared antibody-target annotation; not verified by this project",
            }
            for feature_id, feature_name, target in PBMC_ADT_TARGETS
        ),
        entity_map=adt_map,
        panel_features=tuple(feature_id for feature_id, _name, _target in PBMC_ADT_TARGETS),
        response_scale=PBMC_ADT_RESPONSE,
        semantics="ADT_count",
        entity_label="pbmc_adt_panel",
        kernel=adt_kernel,
    )

    inputs = (transcript_input, adt_input)
    bundle = inject_real_joint_omics_constraints(inputs)
    evaluation = evaluate_real_joint_omics_constraints(bundle)
    return RealDemoCase(
        context_id=PBMC_CONTEXT_ID,
        assembly=assembly,
        inputs=inputs,
        bundle=bundle,
        evaluation=evaluation,
        datasets={
            "transcriptomics": transcript_dataset,
            "surface_proteomics": adt_dataset,
        },
    )


def _intensity_input(
    assembly: AssemblyResult,
    workdir: Path,
    *,
    context_id: str,
    modality: str,
    observation_id: str,
    snapshot_dir: Path,
    entity_map: AnalyteEntityMapSpec,
    entity_entries: Sequence[Mapping[str, Any]],
    analytes: Sequence[str],
    semantics: str,
    entity_label: str,
    response_scale: float,
    sigma: float,
    nonidentifiable_claims: Sequence[str],
    mandatory_nonidentifiable: Sequence[str],
) -> tuple[RealOmicsModalityInput, IntensityDataset]:
    snapshot = load_intensity_table_snapshot(snapshot_dir)
    table = read_intensity_table(snapshot_dir, snapshot)
    panel = adapt_intensity_table(
        table, entity_map, analytes, panel_id=f"{observation_id}-panel", semantics=semantics,
    )
    path = workdir / f"{observation_id}.npz"
    dataset_ref = write_intensity_npz(panel, path, entity_label=entity_label)

    validate_intensity_declarations(
        intended_claims=("distribution_fit",),
        nonidentifiable_claims=nonidentifiable_claims,
        mandatory_nonidentifiable=mandatory_nonidentifiable,
        identifiable_parameter_refs=(),
        time={"kind": "untimed", "values_ref": None},
        design={"batch_key": "processing_batch", "context_key": "biological_context"},
    )

    kernel = lognormal_intensity_kernel(
        observation_id, panel.state_refs, response_scale, sigma,
        observed_axes=("sample", "analyte"),
        observed_unit=panel.unit,
        response_unit="1/mM",
        detection_limit=panel.detection_limit,
    )
    problem = _base_problem(assembly, (kernel,), context_id)
    spec = _intensity_observation_spec(
        problem, kernel, dataset_ref,
        context_id=context_id,
        observation_id=observation_id,
        modality=modality,
        semantics=semantics,
        entity_label=entity_label,
        entity_map_entries=entity_entries,
        calibration_refs=snapshot.calibration_refs,
        nonidentifiable_claims=nonidentifiable_claims,
    )
    binding = attach_observation_data(problem, spec)
    dataset = load_intensity_data(binding, path)
    return (
        RealOmicsModalityInput(
            modality=modality,
            binding=binding,
            dataset=dataset,
            context_id=context_id,
            statistics=("mean", "variance"),
            reduce_axes=("sample",),
        ),
        dataset,
    )


def hela_proteome_case(work_directory: str | Path) -> RealDemoCase:
    """Real HeLa LFQ intensities on two real Reactome modules."""

    workdir = Path(work_directory)
    workdir.mkdir(parents=True, exist_ok=True)
    assembly = hela_assembly()
    entity_map = AnalyteEntityMapSpec(
        "stage-e-real-hela-protein-map-v1",
        (
            AnalyteEntityMapEntry(
                analyte_id="P63208", analyte_name="SKP1",
                entity_id="cul1_skp1_fbxl5_binding:R-HSA-174150", entity_type="protein",
                compartment="cytosol", group_members=("P63208",), gene_refs=("SKP1",),
            ),
            AnalyteEntityMapEntry(
                analyte_id="Q8NE71", analyte_name="ABCF1",
                entity_id="abcf1_eif2_binding:R-HSA-5216139", entity_type="protein",
                compartment="cytosol", group_members=("Q8NE71",), gene_refs=("ABCF1",),
            ),
        ),
        gene_mapping_version="stage-e-real-hela-gene-map-v1",
    )
    entries = (
        {
            "entity_id": "cul1_skp1_fbxl5_binding:R-HSA-174150",
            "entity_type": "protein",
            "compartment": "cytosol",
            "external_ids": {"uniprot": "P63208", "gene_names": ["SKP1"], "reactome": "R-HSA-174150.1"},
            "modification_state": "unmodified",
        },
        {
            "entity_id": "abcf1_eif2_binding:R-HSA-5216139",
            "entity_type": "protein",
            "compartment": "cytosol",
            "external_ids": {"uniprot": "Q8NE71", "gene_names": ["ABCF1"], "reactome": "R-HSA-5216139.1"},
            "modification_state": "unmodified",
        },
    )
    item, dataset = _intensity_input(
        assembly, workdir,
        context_id=HELA_CONTEXT_ID,
        modality="proteomics",
        observation_id="hela_proteome_lfq",
        snapshot_dir=_fixture("stage_e_demo_proteome_subset"),
        entity_map=entity_map,
        entity_entries=entries,
        analytes=("P63208", "Q8NE71"),
        semantics="protein_intensity",
        entity_label="hela_protein_panel",
        response_scale=HELA_RESPONSE_SCALE,
        sigma=HELA_SIGMA,
        nonidentifiable_claims=PROTEOME_NONIDENTIFIABLE,
        mandatory_nonidentifiable=PROTEOME_NONIDENTIFIABLE,
    )
    inputs = (item,)
    bundle = inject_real_joint_omics_constraints(inputs)
    evaluation = evaluate_real_joint_omics_constraints(bundle)
    return RealDemoCase(
        context_id=HELA_CONTEXT_ID,
        assembly=assembly,
        inputs=inputs,
        bundle=bundle,
        evaluation=evaluation,
        datasets={"proteomics": dataset},
    )


def anopheles_metabolome_case(work_directory: str | Path) -> RealDemoCase:
    """Real Anopheles gambiae peak areas on a declared metabolite module.

    This is a standalone species-neutral observation analysis: the real data are
    attached to a declared metabolite module, never to a Drosophila structure.
    """

    workdir = Path(work_directory)
    workdir.mkdir(parents=True, exist_ok=True)
    assembly = anopheles_assembly()
    entity_map = AnalyteEntityMapSpec(
        "stage-e-real-anopheles-metabolite-map-v1",
        (
            AnalyteEntityMapEntry(
                analyte_id="Creatinine", analyte_name="Creatinine",
                entity_id="declared_metabolite:creatinine", entity_type="metabolite",
                compartment="cytosol",
            ),
        ),
    )
    entries = (
        {
            "entity_id": "declared_metabolite:creatinine",
            "entity_type": "metabolite",
            "compartment": "cytosol",
            "external_ids": {"source_name": "Creatinine"},
            "mapping_evidence": "name-level match to the source table; the source carries no structural identifier",
        },
    )
    item, dataset = _intensity_input(
        assembly, workdir,
        context_id=ANOPHELES_CONTEXT_ID,
        modality="metabolomics",
        observation_id="anopheles_metabolome_peak_area",
        snapshot_dir=_fixture("stage_e_demo_metabolome_subset"),
        entity_map=entity_map,
        entity_entries=entries,
        analytes=("Creatinine",),
        semantics="metabolite_relative_intensity",
        entity_label="anopheles_metabolite_panel",
        response_scale=ANOPHELES_RESPONSE_SCALE,
        sigma=ANOPHELES_SIGMA,
        nonidentifiable_claims=METABOLOME_NONIDENTIFIABLE,
        mandatory_nonidentifiable=METABOLOME_NONIDENTIFIABLE,
    )
    inputs = (item,)
    bundle = inject_real_joint_omics_constraints(inputs)
    evaluation = evaluate_real_joint_omics_constraints(bundle)
    return RealDemoCase(
        context_id=ANOPHELES_CONTEXT_ID,
        assembly=assembly,
        inputs=inputs,
        bundle=bundle,
        evaluation=evaluation,
        datasets={"metabolomics": dataset},
    )


def drosophila_metabolome_case(work_directory: str | Path) -> RealDemoCase:
    """DEPRECATED: use :func:`anopheles_metabolome_case`.

    The PLOS Biology data are *Anopheles gambiae*, not *Drosophila*.
    """

    warnings.warn(
        "drosophila_metabolome_case() is deprecated because the PLOS Biology data "
        "are Anopheles gambiae, not Drosophila; use anopheles_metabolome_case().",
        DeprecationWarning,
        stacklevel=2,
    )
    return anopheles_metabolome_case(work_directory)


def declared_latent_simulations(
    case: RealDemoCase,
    *,
    declared_count_concentration: float = 1.0,
    declared_concentration: float = 1.0,
) -> dict[str, Mapping[str, Any]]:
    """Declared latent hypotheses for the conditional-likelihood route.

    These values are declared hypotheses, not fitted states: every modality
    receives a declared concentration in ``mM``.  Count modalities are converted
    to count means by their declared calibration inside the joint evaluation, so
    changing a declared response scale changes the evaluated likelihood.
    """

    simulations: dict[str, Mapping[str, Any]] = {}
    for item in case.inputs:
        kernel = item.binding.kernel
        dataset = item.dataset
        axes = tuple(kernel.observed_axes)
        multi_state = len(kernel.state_refs) > 1
        base_shape = dataset.values.shape[1:] if multi_state else dataset.values.shape
        is_intensity = kernel.likelihood_ref["family"] == "lognormal"
        # Every modality receives a declared concentration; count modalities are
        # converted to count means by their declared calibration before log_prob.
        value = declared_concentration if is_intensity else declared_count_concentration
        unit = "mM"
        states = {
            ref: np.full(base_shape, value, dtype=float) for ref in kernel.state_refs
        }
        simulations[item.modality] = {
            "states": states,
            "axes": axes,
            "coordinates": {axis: dataset.coordinates[axis] for axis in axes},
            "units": {ref: unit for ref in kernel.state_refs},
            "model_digest": case.bundle.summary["source_model_digest"],
            "problem_digest": case.bundle.summary["source_problem_digest"],
            "declared_hypothesis": True,
        }
    return simulations


def evaluate_declared_latents(
    case: RealDemoCase,
    **kwargs: Any,
) -> RealJointOmicsEvaluation:
    """Evaluate the joint bundle with declared latent hypotheses."""

    return evaluate_real_joint_omics_constraints(
        case.bundle, simulations=declared_latent_simulations(case, **kwargs),
    )


def cross_context_inputs(
    work_directory: str | Path,
) -> tuple[RealOmicsModalityInput, RealOmicsModalityInput]:
    """Return two real modality inputs from different contexts."""

    pbmc = pbmc_joint_case(work_directory)
    hela = hela_proteome_case(work_directory)
    return pbmc.inputs[0], hela.inputs[0]


__all__ = [
    "ANOPHELES_CONTEXT_ID",
    "ANOPHELES_ORGANISM",
    "ANOPHELES_ORGANISM_REF",
    "ANOPHELES_RESPONSE_SCALE",
    "ANOPHELES_SIGMA",
    "ANOPHELES_TAXON_ID",
    # Deprecated aliases retained for compatibility; they label the data as
    # Drosophila, which is a corrected provenance bug.  Use the ANOPHELES_* names.
    "DROSOPHILA_CONTEXT_ID",
    "DROSOPHILA_RESPONSE_SCALE",
    "DROSOPHILA_SIGMA",
    "HELA_CONTEXT_ID",
    "PBMC_ADT_TARGETS",
    "PBMC_CONTEXT_ID",
    "PBMC_GENES",
    "RealDemoCase",
    "anopheles_assembly",
    "anopheles_metabolome_case",
    "cross_context_inputs",
    "declared_latent_simulations",
    "evaluate_declared_latents",
    "declared_metabolite_module",
    "declared_transcription_module",
    "drosophila_assembly",
    "drosophila_metabolome_case",
    "hela_assembly",
    "hela_proteome_case",
    "hela_reactome_modules",
    "pbmc_assembly",
    "pbmc_joint_case",
    "pbmc_reactome_module",
]
