"""Stage F0 real transcriptome binding example.

The declared latent model is a *molecule-count* model over a versioned gene
panel: every state is an integer molecule count and the only observation
operator is binomial capture thinning.  No rate law, initial condition or
capture efficiency is identified from the snapshot; the declared values are
explicit hypotheses and the ``simulate / fit / identify`` gates stay closed.

Real counts never enter a normalization, batch-correction or embedding step
here, and a zero count is never turned into a missing value.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .data import CountDataset, load_count_data
from .lifecycle import bind_problem
from .observation import (
    DataBinding,
    attach_observation_data,
    bind_observation,
    binomial_thinning_kernel,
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
from .transcriptome_source import (
    GeneEntityMapEntry,
    GeneEntityMapSpec,
    RealTranscriptomePanel,
    TranscriptomeSnapshot,
    adapt_10x_snapshot,
    load_10x_snapshot,
    read_10x_matrix,
    write_panel_npz,
)


#: Fixed Ensembl gene panel of the committed 10x PBMC 1k subset fixture.
PBMC_PANEL_GENES: tuple[str, ...] = (
    "ENSG00000167286",  # CD3D
    "ENSG00000156738",  # MS4A1
    "ENSG00000090382",  # LYZ
    "ENSG00000105374",  # NKG7
    "ENSG00000115523",  # GNLY
    "ENSG00000196154",  # S100A4
    "ENSG00000019582",  # CD74
    "ENSG00000075624",  # ACTB
)

#: Symbols recorded in the fixture manifest; the entity map must agree with them.
PBMC_PANEL_SYMBOLS: tuple[str, ...] = (
    "CD3D", "MS4A1", "LYZ", "NKG7", "GNLY", "S100A4", "CD74", "ACTB",
)

#: Claims that a single untimed raw-count snapshot cannot support.
REAL_TRANSCRIPTOME_NONIDENTIFIABLE: tuple[str, ...] = (
    "unique_dynamics",
    "absolute_rate",
    "absolute_molecule_number",
    "individual_trajectory",
    "capture_efficiency",
    "reaction_flux",
)

#: The only intended claim a raw untimed count panel may declare in F0.
REAL_TRANSCRIPTOME_ALLOWED_CLAIMS: tuple[str, ...] = ("distribution_fit",)

#: Parameter name of the declared capture-efficiency hypothesis.
CAPTURE_EFFICIENCY_PARAMETER = "q"


def validate_real_transcriptome_declarations(
    *,
    intended_claims: Sequence[str],
    nonidentifiable_claims: Sequence[str],
    identifiable_parameter_refs: Sequence[str] = (),
    time: Mapping[str, Any] | None = None,
    design: Mapping[str, Any] | None = None,
) -> None:
    """Enforce the F0 declaration policy that the generic kernel does not check.

    The generic count gate only rejects overlaps with its own fixed claim tables.
    A real untimed panel therefore needs an adapter-level whitelist: only
    ``distribution_fit`` may be intended, every mandatory non-identifiable claim
    must be declared, the capture efficiency may never be listed as identified,
    the time role must be a single untimed slice, and batch and context keys must
    stay distinguishable.
    """

    from .errors import contract_error

    def fail(path: str, expected: Any, actual: Any, code: str, remedy: str = "") -> None:
        raise contract_error(code, path, expected, actual, stage="claim", blocking_scope="claim", remedy=remedy)

    intended = tuple(intended_claims)
    if not intended:
        fail("/intended_claims", "at least one declared intended claim", intended, "E-CLAIM-001")
    disallowed = sorted(set(intended) - set(REAL_TRANSCRIPTOME_ALLOWED_CLAIMS))
    if disallowed:
        fail(
            "/intended_claims", f"only {list(REAL_TRANSCRIPTOME_ALLOWED_CLAIMS)} for a raw untimed panel",
            disallowed, "E-CLAIM-001",
            remedy="Distribution-level claims only; dynamics, rates and trajectories stay non-identifiable.",
        )
    declared = set(nonidentifiable_claims)
    missing = sorted(set(REAL_TRANSCRIPTOME_NONIDENTIFIABLE) - declared)
    if missing:
        fail(
            "/identifiability/nonidentifiable_claims", "every mandatory non-identifiable claim declared",
            missing, "E-CLAIM-001",
            remedy="A real count panel must keep dynamics, rates, molecule numbers, trajectories, capture efficiency and flux non-identifiable.",
        )
    identified = sorted(set(identifiable_parameter_refs) & {CAPTURE_EFFICIENCY_PARAMETER})
    if identified:
        fail(
            "/identifiability/identifiable_parameter_refs",
            "no capture-efficiency parameter identified from the same counts", identified, "E-CLAIM-001",
            remedy="Capture efficiency requires independent calibration; the count marginal identifies only q*lambda.",
        )
    if time is not None:
        if time.get("kind") != "untimed" or time.get("values_ref") is not None:
            fail(
                "/coordinates/time", "an untimed single slice with values_ref=None", dict(time), "E-TIME-001",
                remedy="A snapshot without physical timestamps must not declare a time axis.",
            )
    if design is not None:
        if design.get("batch_key") == design.get("context_key"):
            fail(
                "/design", "distinct batch and context keys", dict(design), "E-SCHEMA-001",
                remedy="Technical batch and biological context are not one covariate.",
            )


@dataclass(frozen=True)
class RealTranscriptomeExample:
    """Verified real snapshot, adapted panel and its validated observation binding."""

    snapshot: TranscriptomeSnapshot
    entity_map: GeneEntityMapSpec
    panel: RealTranscriptomePanel
    kernel: ObservationKernel
    problem: ProblemSpec
    binding: DataBinding
    dataset: CountDataset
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


def pbmc_entity_map(map_version: str = "10x-pbmc-1k-v3-ensembl-v1") -> GeneEntityMapSpec:
    """Versioned exact mapping for the committed PBMC panel."""

    return GeneEntityMapSpec(
        map_version=map_version,
        entries=tuple(
            GeneEntityMapEntry(
                ensembl_id=gene,
                symbol=symbol,
                entity_id=gene,
                entity_type="mRNA",
                compartment="cytosol",
            )
            for gene, symbol in zip(PBMC_PANEL_GENES, PBMC_PANEL_SYMBOLS)
        ),
    )


def declared_molecule_count_model(state_refs: Sequence[str], symbols: Sequence[str]) -> ModelSpec:
    """Declare integer molecule-count states with unbound reaction structure.

    The channels record that transcription and degradation exist as structure;
    no rate law, parameter value or initial condition is claimed.
    """

    refs = tuple(state_refs)
    entities = tuple(
        EntitySpec(
            ref, "mRNA", name=symbol, compartment="cytosol",
            metadata={"external_ids": {"ensembl": ref, "symbol": symbol}},
        )
        for ref, symbol in zip(refs, symbols)
    )
    variables = tuple(
        VariableSpec(ref, ref, "state", "transcriptome_core", (), (), "molecule", "nonnegative_integer")
        for ref in refs
    )
    channels: list[ReactionSpec] = []
    for ref, symbol in zip(refs, symbols):
        channels.append(ReactionSpec(
            f"transcription_{symbol}", {}, {ref: 1}, {"type": "registered", "version": "1"},
            evidence="declared structure only; no rate law or parameter is identified",
            provenance=({"source": "Stage F0 declaration", "version": "1"},),
        ))
        channels.append(ReactionSpec(
            f"degradation_{symbol}", {ref: 1}, {}, {"type": "registered", "version": "1"},
            evidence="declared structure only; no rate law or parameter is identified",
            provenance=({"source": "Stage F0 declaration", "version": "1"},),
        ))
    return ModelSpec(
        entities=entities,
        variables=variables,
        parameters=(ParameterSpec("q", "1", "unit_interval", bounds=(0.0, 1.0)),),
        channels=tuple(channels),
        state_order=refs,
        channel_order=tuple(item.id for item in channels),
        provenance=({
            "operation": "declared_molecule_count_model",
            "stage": "F0",
            "claim_policy": "structure only; kinetics, initial condition and capture efficiency are unbound hypotheses",
        },),
    )


def _observation_spec(
    problem: ProblemSpec,
    kernel: ObservationKernel,
    dataset_ref: Mapping[str, Any],
    entity_map: GeneEntityMapSpec,
    *,
    observation_id: str,
    intended_claims: Sequence[str],
    nonidentifiable_claims: Sequence[str],
) -> ObservationSpec:
    return ObservationSpec(
        spec_version="1.0.0",
        observation_id=observation_id,
        modality="scrna_seq",
        dataset_ref=dataset_ref,
        entity_map={
            "map_version": entity_map.map_version,
            "entities": tuple(
                {
                    "entity_id": entry.entity_id,
                    "entity_type": entry.entity_type,
                    "compartment": entry.compartment,
                    "external_ids": {"ensembl": entry.ensembl_id, "symbol": entry.symbol},
                }
                for entry in entity_map.entries
            ),
        },
        observed_variables=(
            {
                "name": f"{observation_id}_values",
                "values_ref": "values",
                "data_type": "integer",
                "support": "nonnegative_integer",
                "unit": "molecule",
                "semantics": "UMI_count",
                "axes": kernel.observed_axes,
            },
        ),
        state={
            "dynamic_layers": ("CME",),
            "variables": tuple(
                {
                    "state_id": ref,
                    "entity_id": ref,
                    "semantics": "molecule_count",
                    "unit": "molecule",
                    "support": "nonnegative_integer",
                    "volume_ref": None,
                }
                for ref in kernel.state_refs
            ),
            "physical_decoder_ref": None,
        },
        coordinates={
            "cell_key": "cell",
            "sample_key": "sample",
            "entity_axis": "gene",
            "entity_label": "pbmc_1k_v3_gene_panel",
            "time": {"kind": "untimed", "values_ref": None, "unit": None, "origin": None},
        },
        design={
            "context_key": "donor_context",
            "batch_key": "library_batch",
            "sample_manifest_ref": "10x-pbmc-1k-v3-manifest-v1",
            "independence": "one untimed snapshot; no cell-axis trajectory or physical time is claimed",
        },
        observation_operator={
            "kernel_ref": kernel.id,
            "operator_type": "thinning",
            "expression_ref": "binomial_thinning:1.0",
            "parameters": {"capture_efficiency": "q"},
            "map_from_state_to_observation": "identity_before_thinning",
        },
        likelihood={
            "family": "binomial",
            "support": "nonnegative_integer",
            "dispersion_semantics": "technical_capture",
            "parameter_refs": {"q": "q"},
            "independence_assumptions": ("state_element",),
        },
        intended_claims=tuple(intended_claims),
        identifiability={
            "assumptions": (
                "declared_capture_efficiency_hypothesis",
                "no_external_calibration",
                "conditional_independence_per_state_element",
            ),
            "identifiable_parameter_refs": (),
            "nonidentifiable_claims": tuple(nonidentifiable_claims),
        },
        validation={
            "compile_policy_ref": "stage-f0-real-transcriptome-policy-v1",
            "runtime_tests": (),
            "random_seed_policy": {"algorithm": "PCG64", "stream": "unused_without_simulation"},
            "model_digest": problem.model_digest,
        },
    )


def real_transcriptome_case(
    snapshot_directory: str | Path,
    work_directory: str | Path,
    *,
    entity_map: GeneEntityMapSpec | None = None,
    panel_genes: Sequence[str] = PBMC_PANEL_GENES,
    cell_selection: Sequence[str] | None = None,
    capture_efficiency: float = 0.1,
    expected_digests: Mapping[str, str] | None = None,
    observation_id: str = "real_transcriptome_umi",
    intended_claims: Sequence[str] = ("distribution_fit",),
    nonidentifiable_claims: Sequence[str] = REAL_TRANSCRIPTOME_NONIDENTIFIABLE,
) -> RealTranscriptomeExample:
    """Adapt a verified real snapshot and bind it as a raw-count observation.

    ``capture_efficiency`` is a declared hypothesis required to instantiate the
    thinning kernel; it is never presented as identified from the same counts.
    """

    validate_real_transcriptome_declarations(
        intended_claims=intended_claims,
        nonidentifiable_claims=nonidentifiable_claims,
        identifiable_parameter_refs=(),
        time={"kind": "untimed", "values_ref": None},
        design={"batch_key": "library_batch", "context_key": "donor_context"},
    )
    snapshot = load_10x_snapshot(snapshot_directory, expected_digests=expected_digests)
    matrix = read_10x_matrix(snapshot_directory, snapshot)
    mapping = entity_map or pbmc_entity_map()
    panel = adapt_10x_snapshot(
        matrix, mapping, panel_genes, cell_selection=cell_selection,
        panel_id="pbmc-1k-v3-panel",
    )
    path = Path(work_directory) / f"{panel.panel_id}.npz"
    dataset_ref = write_panel_npz(panel, path, entity_label="pbmc_1k_v3_gene_panel")

    model = declared_molecule_count_model(panel.state_refs, panel.symbols)
    kernel = binomial_thinning_kernel(
        observation_id, panel.state_refs, {"parameter_ref": "q"},
        observed_axes=("cell", "gene"),
    )
    model = bind_observation(model, kernel)
    problem = bind_problem(
        model,
        {"q": float(capture_efficiency)},
        StateInitial({ref: 0 for ref in panel.state_refs}),
        time_span=(0.0, 1.0),
        boundary={},
        inputs={},
        context={"context_id": "10x-pbmc-1k-v3", "snapshot_id": snapshot.snapshot_id},
        scheduled_events=(),
        approximations=(),
        output_grid=(0.0, 1.0),
    )
    spec = _observation_spec(
        problem, kernel, dataset_ref, mapping,
        observation_id=observation_id,
        intended_claims=intended_claims,
        nonidentifiable_claims=nonidentifiable_claims,
    )
    binding = attach_observation_data(problem, spec)
    dataset = load_count_data(binding, path)
    return RealTranscriptomeExample(
        snapshot=snapshot,
        entity_map=mapping,
        panel=panel,
        kernel=kernel,
        problem=problem,
        binding=binding,
        dataset=dataset,
        dataset_ref=dataset_ref,
        path=path,
    )


__all__ = [
    "CAPTURE_EFFICIENCY_PARAMETER",
    "PBMC_PANEL_GENES",
    "PBMC_PANEL_SYMBOLS",
    "REAL_TRANSCRIPTOME_ALLOWED_CLAIMS",
    "REAL_TRANSCRIPTOME_NONIDENTIFIABLE",
    "RealTranscriptomeExample",
    "declared_molecule_count_model",
    "pbmc_entity_map",
    "real_transcriptome_case",
    "validate_real_transcriptome_declarations",
]
