"""Synthetic Stage E1 expression–metabolism example from the Stage E specification.

All values and evidence are synthetic contract material, not curated biology.
The two modules share the enzyme only through an explicit versioned state port.
"""

from __future__ import annotations

from typing import Any

from .constraints import linear_conservation, positivity
from .pathway import (
    AssemblyPlan,
    ClosureSpec,
    ContextProfile,
    EvidenceRecord,
    FocusSpec,
    ModuleSelection,
    ModuleVariantSpec,
    PathwayModuleSpec,
    PortBinding,
    PortRef,
    PortSpec,
    derive_assembly,
    plan_assembly,
    unknown_ref,
)
from .rates import RateDAG, add, div, mul, parameter, state
from .specs import (
    ApproximationRecord,
    EntitySpec,
    ModelBlock,
    ModelSpec,
    ParameterSpec,
    ReactionSpec,
    VariableSpec,
)


def _dag(nodes, output):
    return RateDAG(tuple(nodes), output, metadata={"data_role": "synthetic_E1_contract"})


def _parameter_rate(name: str, unit: str = "mM/s") -> RateDAG:
    return _dag((parameter(name, name, domain="nonnegative", unit=unit),), name)


def _linear_rate(variable_id: str, parameter_id: str) -> RateDAG:
    return _dag((
        state(variable_id, variable_id, domain="nonnegative", unit="mM"),
        parameter(parameter_id, parameter_id, domain="nonnegative", unit="1/s"),
        mul("rate", variable_id, parameter_id, unit="mM/s"),
    ), "rate")


def _catalysis_rate() -> RateDAG:
    return _dag((
        state("A", "A", domain="nonnegative", unit="mM"),
        state("E_in", "E_in", domain="nonnegative", unit="mM"),
        parameter("Km", "Km", domain="positive", unit="mM"),
        parameter("kcat", "kcat", domain="nonnegative", unit="1/s"),
        add("denominator", "A", "Km", unit="mM"),
        div("saturation", "A", "denominator", unit="1"),
        mul("v", "kcat", "E_in", "saturation", unit="mM/s"),
    ), "v")


def _variable(variable_id: str, owner: str, role: str = "state") -> VariableSpec:
    return VariableSpec(
        variable_id, variable_id, role, owner, (), (), "mM", "nonnegative_real",
    )


def _reaction(
    channel_id: str,
    reactants: dict[str, int],
    products: dict[str, int],
    rate: RateDAG,
) -> ReactionSpec:
    return ReactionSpec(
        channel_id, reactants, products, rate,
        evidence="synthetic reaction for E1 mathematical contract",
        provenance=({"source": "Stage E specification", "version": "1"},),
    )


def _evidence(module_id: str) -> tuple[EvidenceRecord, ...]:
    return (EvidenceRecord(
        evidence_id=f"{module_id}-synthetic-evidence",
        source="Stage E synthetic specification",
        version="1",
        evidence_level="synthetic_contract",
        statement="Teaching equations only; no biological database or experimental evidence.",
    ),)


def expression_module() -> PathwayModuleSpec:
    owner = "expression_core"
    variables = (_variable("M", owner), _variable("E", owner))
    channels = (
        _reaction("transcription", {}, {"M": 1}, _parameter_rate("km")),
        _reaction("mrna_decay", {"M": 1}, {}, _linear_rate("M", "gamma_m")),
        _reaction("translation", {}, {"E": 1}, _linear_rate("M", "kp")),
        _reaction("enzyme_decay", {"E": 1}, {}, _linear_rate("E", "gamma_e")),
    )
    model = ModelSpec(
        blocks=(ModelBlock(
            owner, variables=("M", "E"),
            contributions=tuple(item.id for item in channels), constraints=("positive_ME",),
        ),),
        entities=(
            EntitySpec("M", "mRNA", compartment="cytosol", metadata={"external_ids": {"synthetic": "M"}}),
            EntitySpec("E", "enzyme", compartment="cytosol", metadata={"external_ids": {"synthetic": "E"}}),
        ),
        variables=variables,
        parameters=(
            ParameterSpec("km", "mM/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("gamma_m", "1/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("kp", "1/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("gamma_e", "1/s", "nonnegative", bounds=(0.0, None)),
        ),
        channels=channels,
        constraints=(positivity(
            "positive_ME", variables=("M", "E"), hardness="HARD",
            provenance="nonnegative concentration domains; rate evidence remains separately required",
        ),),
        state_order=("M", "E"),
        channel_order=tuple(item.id for item in channels),
    )
    ports = (PortSpec(
        "E_out", "provider", "state", ("E",), (), (), "mM", "nonnegative_real",
        owner, "physical", {"kind": "well_mixed", "compartment": "cytosol"}, "forbidden",
    ),)
    return PathwayModuleSpec(
        "1.0", "gene_expression", "1.0.0", "gene_regulation", model,
        ports=ports,
        entity_map_ref={"version": "synthetic-entities-v1", "pathway_refs": ({"id": "gene_expression"},)},
        evidence=_evidence("gene_expression"),
        validation={"status": "synthetic_contract", "equation_form": "continuous_concentration"},
        provenance=({"provenance_id": "expression-source", "source": "Stage E", "version": "1"},),
    )


def _metabolism_model(include_exchange: bool = True) -> ModelSpec:
    owner = "metabolic_core"
    variables = (
        _variable("A", owner), _variable("B", owner), _variable("E_in", owner, "external"),
    )
    catalysis = _reaction("catalysis", {"A": 1}, {"B": 1}, _catalysis_rate())
    channels = [catalysis]
    if include_exchange:
        channels.extend((
            _reaction("uptake_A", {}, {"A": 1}, _parameter_rate("u_A")),
            _reaction("clearance_B", {"B": 1}, {}, _parameter_rate("u_B")),
        ))
    constraints = (
        positivity(
            "positive_AB", variables=("A", "B"), hardness="HARD",
            provenance="nonnegative concentration domains; rate evidence remains separately required",
        ),
        linear_conservation(
            "catalytic_conservation", [[1.0, 1.0]], hardness="HARD",
            scope={"variables": ("A", "B"), "channels": ("catalysis",)},
            stage="COMPILE", requires=(), tolerance=1e-12,
            provenance={
                "version": "1", "evidence": "A->B stoichiometry",
                "scope_limit": "catalysis only; uptake_A and clearance_B are explicit open-boundary channels",
            },
        ),
    )
    return ModelSpec(
        blocks=(ModelBlock(
            owner, variables=("A", "B", "E_in"),
            contributions=tuple(item.id for item in channels),
            constraints=tuple(item.id for item in constraints),
        ),),
        entities=(
            EntitySpec("A", "metabolite", compartment="cytosol", metadata={"external_ids": {"synthetic": "A"}}),
            EntitySpec("B", "metabolite", compartment="cytosol", metadata={"external_ids": {"synthetic": "B"}}),
            EntitySpec("E_in", "enzyme_external_reference", compartment="cytosol", metadata={"external_ids": {"synthetic": "E"}}),
        ),
        variables=variables,
        parameters=(
            ParameterSpec("kcat", "1/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("Km", "mM", "positive", bounds=(0.0, None)),
            ParameterSpec("u_A", "mM/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("u_B", "mM/s", "nonnegative", bounds=(0.0, None)),
        ),
        channels=tuple(channels),
        constraints=constraints,
        state_order=("A", "B"),
        channel_order=tuple(item.id for item in channels),
    )


def no_exchange_approximation() -> ApproximationRecord:
    return ApproximationRecord(
        id="closed-no-exchange",
        source_model="metabolic_conversion:1.0.0",
        source_level="open ODE",
        target_level="catalysis-only ODE",
        assumptions=("exchange processes are deliberately removed for a synthetic variant test",),
        dropped_terms=("u_A", "u_B"),
        validity_domain="contract demonstration only; no biological validity claimed",
        tolerance="not estimated",
    )


def external_enzyme_approximation() -> ApproximationRecord:
    return ApproximationRecord(
        id="external-enzyme-boundary",
        source_model="gene_expression + metabolic_conversion",
        source_level="four-state ODE",
        target_level="boundary-driven two-state ODE",
        assumptions=("enzyme concentration is supplied as the explicit external input E_ext",),
        dropped_terms=("transcription", "mRNA decay", "translation", "enzyme decay"),
        validity_domain="metabolic response contract only; not transcription/translation simulation",
        tolerance="not estimated",
    )


def metabolic_module() -> PathwayModuleSpec:
    base = _metabolism_model()
    reduced = base.updated(
        channels=(base.channels[0],),
        channel_order=("catalysis",),
        blocks=(base.blocks[0].updated(contributions=("catalysis",)),),
        provenance=({"variant": "closed_no_exchange", "structural_change": True},),
    )
    ports = (
        PortSpec(
            "E_accept", "acceptor", "state", ("E_in",), (), (), "mM", "nonnegative_real",
            "metabolic_core", "physical", {"kind": "well_mixed", "compartment": "cytosol"}, "required",
        ),
        PortSpec(
            "A_exchange", "acceptor", "flux", (), (), (), "mM/s", "real",
            "metabolic_core", "physical", {"kind": "well_mixed", "compartment": "cytosol"}, "optional",
        ),
        PortSpec(
            "B_exchange", "acceptor", "flux", (), (), (), "mM/s", "real",
            "metabolic_core", "physical", {"kind": "well_mixed", "compartment": "cytosol"}, "optional",
        ),
    )
    variant = ModuleVariantSpec(
        "closed_no_exchange", reduced, ports, approximation_ref="closed-no-exchange",
    )
    return PathwayModuleSpec(
        "1.0", "metabolic_conversion", "1.0.0", "metabolism", base,
        ports=ports,
        variants=(variant,),
        entity_map_ref={"version": "synthetic-entities-v1", "pathway_refs": ({"id": "metabolic_conversion"},)},
        evidence=_evidence("metabolic_conversion"),
        validation={"status": "synthetic_contract", "equation_form": "continuous_concentration"},
        provenance=({"provenance_id": "metabolism-source", "source": "Stage E", "version": "1"},),
    )


def synthetic_context() -> ContextProfile:
    return ContextProfile(
        "synthetic-well-mixed-cell",
        {"id": "synthetic_organism"},
        {"id": "synthetic_cell"},
        {"id": "synthetic_tissue"},
        unknown_ref("developmental stage is outside this contract"),
        {"id": "synthetic_control"},
        {"id": "defined_synthetic_medium"},
        compartments=({"id": "cytosol"},),
        evidence_refs=({"id": "gene_expression-synthetic-evidence"}, {"id": "metabolic_conversion-synthetic-evidence"}),
        provenance=({"provenance_id": "synthetic-context", "source": "Stage E", "version": "1"},),
    )


def enzyme_binding() -> PortBinding:
    return PortBinding(
        "bind-enzyme",
        PortRef("gene_expression", "E_out", "1.0.0"),
        PortRef("metabolic_conversion", "E_accept", "1.0.0"),
        provenance=({"provenance_id": "enzyme-port-link", "source": "Stage E", "version": "1"},),
    )


def external_enzyme_closure() -> ClosureSpec:
    return ClosureSpec(
        "close-enzyme-external",
        PortRef("metabolic_conversion", "E_accept", "1.0.0"),
        "external_input",
        {"input_id": "E_ext", "kind": "external_enzyme_concentration", "version": "1"},
        "mM",
        approximation_ref="external-enzyme-boundary",
        evidence_refs=({"id": "metabolic_conversion-synthetic-evidence"},),
    )


def expression_metabolic_plan(variant_id: str = "base") -> AssemblyPlan:
    approximations = (no_exchange_approximation(),) if variant_id != "base" else ()
    return plan_assembly(
        modules=(expression_module(), metabolic_module()),
        context=synthetic_context(),
        focus=FocusSpec(
            "synthetic-expression-metabolic-response",
            pathway_refs=({"id": "gene_expression"}, {"id": "metabolic_conversion"}),
            dynamic_layers=("ODE",),
            time_regime="transient",
            space_regime="well_mixed",
            intended_claims=("claim.synthetic_metabolic_response",),
        ),
        selections=(
            ModuleSelection("gene_expression", "1.0.0"),
            ModuleSelection("metabolic_conversion", "1.0.0", variant_id),
        ),
        port_bindings=(enzyme_binding(),),
        approximations=approximations,
        plan_id="synthetic-expression-metabolism",
    )


def instance_enzyme_binding(source_instance: str, target_instance: str) -> PortBinding:
    """Bind one expression instance to one metabolic instance by instance ID."""

    return PortBinding(
        f"bind-enzyme-{source_instance}-{target_instance}",
        PortRef("gene_expression", "E_out", "1.0.0", source_instance),
        PortRef("metabolic_conversion", "E_accept", "1.0.0", target_instance),
        provenance=({"provenance_id": "enzyme-port-link", "source": "Stage E", "version": "1"},),
    )


def two_instance_plan(variant_id: str = "base") -> AssemblyPlan:
    """Two independent expression–metabolism pairs from one module library.

    Each module is instantiated twice; the instances own disjoint global ID
    namespaces and are connected only through instance-qualified port bindings.
    """

    approximations = (no_exchange_approximation(),) if variant_id != "base" else ()
    return plan_assembly(
        modules=(expression_module(), metabolic_module()),
        context=synthetic_context(),
        focus=FocusSpec(
            "synthetic-two-instance-response",
            pathway_refs=({"id": "gene_expression"}, {"id": "metabolic_conversion"}),
            dynamic_layers=("ODE",),
            time_regime="transient",
            space_regime="well_mixed",
            intended_claims=("claim.synthetic_metabolic_response",),
        ),
        selections=(
            ModuleSelection("gene_expression", "1.0.0", "base", "gene_alpha"),
            ModuleSelection("gene_expression", "1.0.0", "base", "gene_beta"),
            ModuleSelection("metabolic_conversion", "1.0.0", variant_id, "pathway_alpha"),
            ModuleSelection("metabolic_conversion", "1.0.0", variant_id, "pathway_beta"),
        ),
        port_bindings=(
            instance_enzyme_binding("gene_alpha", "pathway_alpha"),
            instance_enzyme_binding("gene_beta", "pathway_beta"),
        ),
        approximations=approximations,
        plan_id="synthetic-two-instance",
    )


def two_instance_parameters() -> dict[str, float]:
    parameters: dict[str, float] = {}
    for namespace in ("gene_alpha", "gene_beta"):
        parameters.update({
            f"{namespace}:km": 0.4,
            f"{namespace}:gamma_m": 0.1,
            f"{namespace}:kp": 0.2,
            f"{namespace}:gamma_e": 0.05,
        })
    for namespace in ("pathway_alpha", "pathway_beta"):
        parameters.update({
            f"{namespace}:kcat": 0.3,
            f"{namespace}:Km": 2.0,
            f"{namespace}:u_A": 0.7,
            f"{namespace}:u_B": 0.2,
        })
    return parameters


def boundary_driven_plan(parent: AssemblyPlan | None = None) -> AssemblyPlan:
    parent = parent or expression_metabolic_plan()
    return derive_assembly(
        parent,
        selection_delta={"remove": ("gene_expression",)},
        closure_delta=(external_enzyme_closure(),),
        approximation_delta=(external_enzyme_approximation(),),
    )


def full_parameters() -> dict[str, float]:
    return {
        "gene_expression:km": 0.4,
        "gene_expression:gamma_m": 0.1,
        "gene_expression:kp": 0.2,
        "gene_expression:gamma_e": 0.05,
        "metabolic_conversion:kcat": 0.3,
        "metabolic_conversion:Km": 2.0,
        "metabolic_conversion:u_A": 0.7,
        "metabolic_conversion:u_B": 0.2,
    }


def boundary_parameters() -> dict[str, float]:
    return {
        "metabolic_conversion:kcat": 0.3,
        "metabolic_conversion:Km": 2.0,
        "metabolic_conversion:u_A": 0.7,
        "metabolic_conversion:u_B": 0.2,
    }


__all__ = [
    "boundary_driven_plan", "boundary_parameters", "enzyme_binding", "expression_metabolic_plan",
    "expression_module", "external_enzyme_approximation", "external_enzyme_closure", "full_parameters",
    "instance_enzyme_binding", "metabolic_module", "no_exchange_approximation", "synthetic_context",
    "two_instance_parameters", "two_instance_plan",
]
