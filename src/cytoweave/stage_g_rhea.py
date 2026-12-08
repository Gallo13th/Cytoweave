"""Stage G1 Rhea pathway vertical slice: a declared four-state buffered ODE.

The slice is deliberately narrow and explicitly non-biological in its kinetics.
It takes the pinned, byte-verified *Rhea* snapshot from
:mod:`cytoweave.rhea_source` (fixed reaction participants, direction,
stoichiometry and UniProt enzyme evidence), maps the four measured pyrimidine
analytes (measured in *Anopheles gambiae*; the Rhea/UniProt structural evidence
itself is independently *Drosophila melanogaster* taxon 7227) to four dynamic
states

* UMP,
* UDP,
* UTP,
* UDP-glucose,

and treats every remaining Rhea participant (ATP, ADP, glucose-1-phosphate,
diphosphate and H+) as an **explicitly declared buffered species**.  Each
buffered species is a module variable, port, fixed-parameter closure and
:class:`~cytoweave.specs.ApproximationRecord`; the assembled ODE therefore
contains them as named constants rather than silently deleting them.

What this module does *not* claim
---------------------------------
Rhea and UniProt supply reaction **structure and enzyme evidence only**.  No
``kcat``, ``Km``, flux or measured rate enters any declaration here.  Every
selected reaction receives an independent *synthetic* kinetic overlay
(:class:`cytoweave.pathway_source.KineticOverlay`) whose rate constant is an
arbitrary declared demonstration value bound at problem-binding time.  The
reported readiness keeps ``simulation_ready``/``fit_ready``/``identify_ready``
closed and ``real_kinetics_claimed`` false; the only executed claims are
structural plus the preregistered conservation demonstration.

The hard pyrimidine invariant (one uracil moiety per state) is declared as a
``C S = 0`` certificate over the fixed reaction structure and is then revalidated
on the simulated trajectory against a preregistered drift tolerance.  Drift is
checked, never assumed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType
import math
import numbers
from typing import Any

import numpy as np

from .backends import (
    SimulationResult,
    compile as compile_backend,
    simulate,
)
from .constraints import evaluate_constraints, linear_conservation, positivity
from .errors import FrozenMap, TestStatus, contract_error, contract_fail
from .lifecycle import bind_problem
from .pathway import (
    AssemblyPlan,
    AssemblyResult,
    ClosureMode,
    ClosureSpec,
    ContextProfile,
    EvidenceRecord,
    FocusSpec,
    ModuleSelection,
    PathwayKind,
    PathwayModuleSpec,
    PortClosure,
    PortRef,
    PortRole,
    PortSemantics,
    PortSpec,
    RequirementKind,
    RequirementSpec,
    TimeSemantics,
    assemble_pathways,
    plan_assembly,
    unknown_ref,
)
from .pathway_source import KineticOverlay
from .rates import RateDAG, mul, parameter, pow, state
from .reaction import state_change_matrix
from .rhea_source import RheaPathwayProjection, RheaReaction, adapt_rhea_snapshot, load_rhea_snapshot
from .specs import (
    ApproximationRecord,
    EntitySpec,
    ModelBlock,
    ModelSpec,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    StateInitial,
    VariableSpec,
)
from .units import UnitParseError, compatible, parse_unit


# ---------------------------------------------------------------------------
# Pinned source identity and declared slice constants

#: Rhea snapshot release used by this slice.
G1_RELEASE = "2026_04"

#: SHA-256 of the pinned ``rhea_dme_metabolite_pathways/snapshot.json`` fixture.
G1_SNAPSHOT_DIGEST = "71bcbe8b6aca12ac4d6a8596251dcfecfb02061d4070acfc030ef6196e70c000"

#: Analyte panel carried by the pinned snapshot; only the four pyrimidines map.
G1_OBSERVED_ANALYTES: tuple[str, ...] = (
    "GABA", "β-Alanine", "Xanthine", "Valine", "UMP", "UDP- glucose", "UTP", "UDP",
)

#: Canonical Rhea-analyte label -> local dynamic state ID, in declared state order.
G1_STATE_IDS: tuple[tuple[str, str], ...] = (
    ("UMP", "UMP"),
    ("UDP", "UDP"),
    ("UTP", "UTP"),
    ("UDP- glucose", "UDP_glucose"),
)

#: Declared buffer identity: ChEBI participant -> local buffered-species state ID.
G1_BUFFER_IDS: tuple[tuple[str, str], ...] = (
    ("CHEBI:30616", "ATP"),
    ("CHEBI:456216", "ADP"),
    ("CHEBI:58601", "glucose_1_phosphate"),
    ("CHEBI:33019", "diphosphate"),
    ("CHEBI:15378", "proton"),
)

G1_MODULE_ID = "rhea_pyrimidine_buffered"
G1_MODULE_VERSION = "1.0.0"
G1_OWNER = "pyrimidine_core"
G1_COMPARTMENT = "cytosol"

G1_STRUCTURE_EVIDENCE_ID = "rhea-pyrimidine-structure-evidence"
G1_SYNTHETIC_KINETICS_EVIDENCE_ID = "g1-synthetic-kinetic-overlay-evidence"

#: Preregistered maximum absolute pyrimidine-sum drift over one demonstrated run.
G1_CONSERVATION_MAX_DRIFT = 1.0e-6

#: Preregistered tolerance handed to the HARD ``linear_conservation`` constraint.
G1_CONSERVATION_TOLERANCE: Mapping[str, float] = MappingProxyType(
    {"atol": G1_CONSERVATION_MAX_DRIFT, "rtol": 1.0e-9},
)

G1_DEFAULT_TIME_SPAN: tuple[float, float] = (0.0, 30.0)
G1_DEFAULT_OUTPUT_SLICES = 61
G1_DEFAULT_INITIAL: Mapping[str, float] = MappingProxyType(
    {"UMP": 1.0, "UDP": 0.1, "UTP": 0.1, "UDP_glucose": 0.0},
)

#: Arbitrary declared demonstration rate constants, keyed by local parameter ID.
#: These are *not* estimates; every one is an explicitly non-fitted placeholder.
G1_DECLARED_RATE_VALUES: Mapping[str, float] = MappingProxyType(
    {
        "rate_UTP_to_UDP_glucose": 0.35,
        "rate_UMP_to_UDP": 0.60,
        "rate_UDP_to_UTP": 0.60,
    },
)

#: Claims this slice may execute; they are structural/conservation claims only.
G1_DECLARED_CLAIMS: tuple[str, ...] = (
    "claim.rhea_structure_slice",
    "claim.explicit_buffered_cofactors",
    "claim.pyrimidine_conservation",
)

#: Claims this slice must never make.
G1_DISABLED_CLAIMS: tuple[str, ...] = (
    "claim.absolute_concentration",
    "claim.absolute_rate",
    "claim.reaction_flux",
    "claim.kcat",
    "claim.km",
    "claim.identified_parameters",
    "claim.unique_dynamics",
    "claim.biological_mechanism",
    "claim.parameter_estimate",
)

_STATE_ID_BY_ANALYTE = MappingProxyType(dict(G1_STATE_IDS))
_BUFFER_ID_BY_CHEBI = MappingProxyType(dict(G1_BUFFER_IDS))
_ANALYTE_BY_STATE_ID = MappingProxyType({state_id: analyte for analyte, state_id in G1_STATE_IDS})


# ---------------------------------------------------------------------------
# Small helpers


_fail = partial(contract_fail, stage="compile")


def _state_id(canonical_id: str) -> str:
    try:
        return _STATE_ID_BY_ANALYTE[canonical_id]
    except KeyError as error:
        raise contract_error(
            "E-SOURCE-004", "/canonical_id",
            "one of the four declared pyrimidine analyte labels",
            canonical_id, stage="compile", blocking_scope="compile",
            remedy="Extend G1_STATE_IDS together with the pinned snapshot; never guess an identity.",
        ) from error


def _slug(reaction_id: str) -> str:
    return reaction_id.replace(":", "_")


def _buffer_species_id(chebi_id: str) -> str:
    try:
        return _BUFFER_ID_BY_CHEBI[chebi_id]
    except KeyError as error:
        raise contract_error(
            "E-SCHEMA-001", "/participants",
            "a declared buffered-species identity", chebi_id,
            stage="compile", blocking_scope="compile",
            remedy="Declare the new buffered participant in G1_BUFFER_IDS; never drop it silently.",
        ) from error


def _finite_nonnegative(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _fail("E-NUM-001", path, "finite non-negative real", value)
    result = float(value)
    if not math.isfinite(result):
        _fail("E-NUM-001", path, "finite non-negative real", value)
    if result < 0:
        _fail("E-STATE-001", path, "non-negative declared value", value)
    return result


def _finite_positive(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _fail("E-NUM-001", path, "finite positive real", value)
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        _fail("E-NUM-001", path, "finite positive real", value)
    return result


def _state_matrix(projection: RheaPathwayProjection) -> tuple[tuple[float, ...], ...]:
    """Return the ``S[state, reaction]`` stoichiometry over the four mapped states.

    Rows follow the declared :data:`G1_STATE_IDS` order, not the observed-panel
    order, so the module state order stays stable across analyzer layouts.
    """

    state_ids = tuple(item[1] for item in G1_STATE_IDS)
    mapped = {_state_id(item) for item in projection.mapped_analytes}
    if mapped != set(state_ids):
        _fail(
            "E-SOURCE-002", "/mapped_analytes", state_ids, tuple(sorted(mapped)),
            remedy="The G1 slice is pinned to the four declared pyrimidine states.",
        )
    position = {state_id: index for index, state_id in enumerate(state_ids)}
    matrix = np.zeros((len(state_ids), len(projection.reactions)), dtype=float)
    for column, reaction in enumerate(projection.reactions):
        for sign, participants in ((-1.0, reaction.reactants), (1.0, reaction.products)):
            dynamic = [
                participant for participant in participants
                if participant.chebi_id in projection.canonical_by_chebi
            ]
            if len(dynamic) != 1:
                _fail(
                    "E-CAP-001", f"/reactions/{reaction.reaction_id}",
                    "exactly one mapped dynamic participant per reaction side",
                    tuple(item.chebi_id for item in dynamic),
                    remedy="G1 is a four-state single-substrate/single-product slice.",
                )
            participant = dynamic[0]
            canonical = projection.canonical_by_chebi[participant.chebi_id]
            matrix[position[_state_id(canonical)], column] += sign * participant.coefficient
    return tuple(tuple(float(item) for item in row) for row in matrix)


def g1_conservation_matrix(
    projection: RheaPathwayProjection,
) -> tuple[tuple[float, ...], ...]:
    """Return the declared pyrimidine row ``C`` after checking ``C S = 0``.

    The invariant is declared domain knowledge: each of the four mapped states
    carries exactly one uracil moiety.  The fixed Rhea stoichiometry must satisfy
    the certificate exactly; otherwise the slice fails rather than weakening the
    invariant to a soft penalty.
    """

    if not isinstance(projection, RheaPathwayProjection):
        _fail("E-SCHEMA-001", "/projection", "RheaPathwayProjection", type(projection).__name__)
    state_ids = tuple(item[1] for item in G1_STATE_IDS)
    structural = np.asarray(_state_matrix(projection), dtype=float)
    certificate = np.ones((1, len(state_ids)), dtype=float)
    residual = certificate @ structural
    if not np.all(residual == 0.0):
        _fail(
            "E-CONSERV-001", "/reactions",
            "C S = 0 for the declared pyrimidine-carrier invariant",
            tuple(tuple(float(item) for item in row) for row in residual),
            remedy="A non-conserving stoichiometry cannot be rescued by a soft penalty or a tolerance.",
        )
    return tuple(tuple(float(item) for item in row) for row in certificate)


# ---------------------------------------------------------------------------
# Immutable slice reports


@dataclass(frozen=True)
class BufferedSpecies:
    """One explicit, fixed-level Rhea participant outside the dynamic state order."""

    species_id: str
    name: str
    chebi_id: str
    unit: str
    reaction_ids: tuple[str, ...]
    reaction_roles: tuple[str, ...]
    coefficients: Mapping[str, int]
    approximation_id: str

    def __post_init__(self) -> None:
        for name in ("species_id", "name", "chebi_id", "unit", "approximation_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"BufferedSpecies.{name} must be a non-empty string")
        object.__setattr__(self, "reaction_ids", tuple(self.reaction_ids))
        object.__setattr__(self, "reaction_roles", tuple(self.reaction_roles))
        object.__setattr__(self, "coefficients", FrozenMap(dict(self.coefficients)))


@dataclass(frozen=True)
class G1ConservationCheck:
    """Result of one HARD pyrimidine-conservation trajectory check."""

    constraint_id: str
    status: TestStatus
    passed: bool
    constraint_status: TestStatus
    positivity_status: TestStatus
    hard_report_valid: bool
    allowed_drift: float
    initial_total: float
    terminal_total: float
    max_absolute_drift: float
    max_relative_drift: float
    structural_max: float
    n_times: int
    trajectory_totals: tuple[float, ...]
    evaluated_times: tuple[float, ...]


@dataclass(frozen=True)
class G1RheaSlice:
    """Assembled four-state buffered Rhea ODE with its declared provenance."""

    projection: RheaPathwayProjection
    module: PathwayModuleSpec
    overlays: tuple[KineticOverlay, ...]
    buffered_species: tuple[BufferedSpecies, ...]
    approximations: tuple[ApproximationRecord, ...]
    buffer_levels: Mapping[str, float]
    conservation_matrix: tuple[tuple[float, ...], ...]
    plan: AssemblyPlan
    assembly: AssemblyResult

    @property
    def model(self) -> ModelSpec:
        return self.assembly.model

    @property
    def module_digest(self) -> str:
        return self.module.module_digest

    @property
    def plan_digest(self) -> str:
        return self.plan.plan_digest

    @property
    def model_digest(self) -> str:
        return self.model.model_digest

    @property
    def state_order(self) -> tuple[str, ...]:
        return self.model.state_order

    @property
    def channel_order(self) -> tuple[str, ...]:
        return self.model.channel_order

    @property
    def readiness(self) -> Mapping[str, Any]:
        approx_ids = {item.id for item in self.plan.approximations}
        closure_ports = {item.target_port_ref.port_id for item in self.plan.closures}
        explicit_buffers = bool(self.buffered_species) and all(
            item.approximation_id in approx_ids
            and f"buffer-{item.species_id}" in closure_ports
            for item in self.buffered_species
        )
        overlay_complete = {item.reaction_id for item in self.overlays} == {
            item.reaction_id for item in self.projection.reactions
        }
        return MappingProxyType({
            "structure_ready": bool(self.projection.readiness.get("structure_ready", False)),
            "observation_mapping_ready": bool(
                self.projection.readiness.get("observation_mapping_ready", False)
            ),
            "kinetic_overlay_complete": overlay_complete,
            "buffered_species_explicit": explicit_buffers,
            "conservation_structural": True,
            "ode_assembled": True,
            "synthetic_ode_executable": True,
            # The declared ODE is executable, but no real-kinetics claim is open.
            "simulation_ready": False,
            "fit_ready": False,
            "identify_ready": False,
            "real_kinetics_claimed": False,
        })

    @property
    def declared_claims(self) -> tuple[str, ...]:
        return G1_DECLARED_CLAIMS

    @property
    def disabled_claims(self) -> tuple[str, ...]:
        return G1_DISABLED_CLAIMS


@dataclass(frozen=True, eq=False)
class G1RheaDemonstration:
    """One executed synthetic demonstration plus its conservation evidence."""

    slice: G1RheaSlice
    problem: ProblemSpec
    result: SimulationResult
    check: G1ConservationCheck
    rate_bindings: Mapping[str, float]
    rate_binding_role: str

    @property
    def readiness(self) -> Mapping[str, Any]:
        combined = dict(self.slice.readiness)
        combined.update({
            "synthetic_ode_executed": True,
            "conservation_demonstrated": self.check.passed,
            "trajectory_hard_constraints_valid": self.check.hard_report_valid,
        })
        return MappingProxyType(combined)

    @property
    def declared_claims(self) -> tuple[str, ...]:
        return G1_DECLARED_CLAIMS

    @property
    def disabled_claims(self) -> tuple[str, ...]:
        return G1_DISABLED_CLAIMS


# ---------------------------------------------------------------------------
# Source loading


def default_g1_rhea_snapshot_path() -> Path:
    """Return the pinned Rhea fixture path used by the G1 contract."""

    return (
        Path(__file__).resolve().parents[2]
        / "tests" / "fixtures" / "rhea_dme_metabolite_pathways" / "snapshot.json"
    )


def load_g1_rhea_projection(snapshot_path: str | Path | None = None) -> RheaPathwayProjection:
    """Load the pinned Rhea snapshot and project it onto the pyrimidine panel.

    Release, byte digest, license, raw-source digests, exact entity mapping and
    UniProt enzyme evidence are all enforced by :mod:`cytoweave.rhea_source`
    before this function accepts the projection.
    """

    path = default_g1_rhea_snapshot_path() if snapshot_path is None else snapshot_path
    snapshot = load_rhea_snapshot(
        path, expected_release=G1_RELEASE, expected_digest=G1_SNAPSHOT_DIGEST,
    )
    projection = adapt_rhea_snapshot(snapshot, observed_analytes=G1_OBSERVED_ANALYTES)
    if len(projection.reactions) != 3:
        _fail(
            "E-SOURCE-002", "/reactions", "exactly the three pinned pyrimidine reactions",
            tuple(item.reaction_id for item in projection.reactions),
            remedy="Adapt a new pinned snapshot and declare the new slice explicitly.",
        )
    if set(projection.mapped_analytes) != {item[0] for item in G1_STATE_IDS}:
        _fail(
            "E-SOURCE-002", "/mapped_analytes",
            tuple(item[0] for item in G1_STATE_IDS), projection.mapped_analytes,
        )
    for reaction in projection.reactions:
        if not reaction.enzymes:
            _fail("E-SOURCE-003", f"/reactions/{reaction.reaction_id}", "UniProt enzyme evidence", ())
        for enzyme in reaction.enzymes:
            if enzyme.taxon_id != projection.context_taxon_id:
                _fail(
                    "E-CONTEXT-001", f"/reactions/{reaction.reaction_id}/enzymes",
                    projection.context_taxon_id, enzyme.taxon_id,
                )
    if not bool(projection.readiness.get("structure_ready", False)):
        _fail("E-SOURCE-002", "/readiness", "structure_ready projection", projection.readiness)
    return projection


# ---------------------------------------------------------------------------
# Explicit buffered species


def g1_buffered_species(projection: RheaPathwayProjection) -> tuple[BufferedSpecies, ...]:
    """Derive every non-dynamic Rhea participant as an explicit buffered species.

    The species set is fixed by :data:`G1_BUFFER_IDS`; an unexpected participant
    fails instead of being silently dropped or silently treated as a dynamic
    state.  Each record keeps its ChEBI identity, Rhea reaction roles and
    stoichiometric coefficients.
    """

    if not isinstance(projection, RheaPathwayProjection):
        _fail("E-SCHEMA-001", "/projection", "RheaPathwayProjection", type(projection).__name__)
    mapped_chebi = set(projection.canonical_by_chebi)
    names: dict[str, str] = {}
    chebi_by_id: dict[str, str] = {}
    coefficients: dict[str, dict[str, int]] = {}
    roles: dict[str, list[str]] = {}
    reaction_order: dict[str, list[str]] = {}
    for reaction in projection.reactions:
        for role, participants in (("reactant", reaction.reactants), ("product", reaction.products)):
            for participant in participants:
                if participant.chebi_id in mapped_chebi:
                    continue
                try:
                    species_id = _BUFFER_ID_BY_CHEBI[participant.chebi_id]
                except KeyError as error:
                    raise contract_error(
                        "E-SCHEMA-001", f"/reactions/{reaction.reaction_id}/participants",
                        "a declared buffered-species identity",
                        {"chebi_id": participant.chebi_id, "name": participant.name},
                        stage="compile", blocking_scope="compile",
                        remedy="Declare the new buffered participant in G1_BUFFER_IDS; never drop it silently.",
                    ) from error
                if species_id in chebi_by_id and chebi_by_id[species_id] != participant.chebi_id:
                    _fail(
                        "E-SOURCE-003", "/buffered_species",
                        "one ChEBI identity per buffered species",
                        (chebi_by_id[species_id], participant.chebi_id),
                    )
                names.setdefault(species_id, participant.name)
                chebi_by_id[species_id] = participant.chebi_id
                coefficients.setdefault(species_id, {})[reaction.reaction_id] = participant.coefficient
                roles.setdefault(species_id, []).append(f"{reaction.reaction_id}:{role}")
                reaction_order.setdefault(species_id, []).append(reaction.reaction_id)
    expected = tuple(species_id for _, species_id in G1_BUFFER_IDS)
    if set(names) != set(expected):
        _fail(
            "E-SOURCE-002", "/buffered_species", expected, tuple(sorted(names)),
            remedy="The pinned slice must expose exactly the declared buffered cofactors.",
        )
    ordered = []
    for _, species_id in G1_BUFFER_IDS:
        ordered.append(BufferedSpecies(
            species_id=species_id,
            name=names[species_id],
            chebi_id=chebi_by_id[species_id],
            unit="1",
            reaction_ids=tuple(dict.fromkeys(reaction_order[species_id])),
            reaction_roles=tuple(roles[species_id]),
            coefficients=coefficients[species_id],
            approximation_id=f"fixed-buffer-{species_id}",
        ))
    return tuple(ordered)


def _validated_buffer_levels(
    species: Sequence[BufferedSpecies],
    levels: Mapping[str, Any] | None,
) -> dict[str, float]:
    selected = dict(G1_DEFAULT_BUFFER_LEVELS) if levels is None else dict(levels)
    expected = {item.species_id for item in species}
    if set(selected) != expected:
        _fail(
            "E-SCHEMA-001", "/buffer_levels", sorted(expected), sorted(selected),
            remedy="Every declared buffered species needs exactly one fixed level.",
        )
    return {
        item.species_id: _finite_nonnegative(
            selected[item.species_id], f"/buffer_levels/{item.species_id}",
        )
        for item in species
    }


G1_DEFAULT_BUFFER_LEVELS: Mapping[str, float] = MappingProxyType(
    {species_id: 1.0 for _, species_id in G1_BUFFER_IDS}
)


def declared_buffer_levels() -> Mapping[str, float]:
    """Return the declared dimensionless buffered-pool levels (all unity)."""

    return MappingProxyType(dict(G1_DEFAULT_BUFFER_LEVELS))


def g1_buffer_approximations(
    species: Sequence[BufferedSpecies],
) -> tuple[ApproximationRecord, ...]:
    """Return one explicit ``ApproximationRecord`` per buffered species."""

    records = []
    for item in species:
        records.append(ApproximationRecord(
            id=item.approximation_id,
            source_model=f"Rhea {G1_RELEASE} reaction structure",
            source_level="reaction network with a dynamic buffered cofactor",
            target_level="four-state ODE with a fixed buffered cofactor level",
            assumptions=(
                f"{item.name} ({item.chebi_id}) is held at one declared constant "
                f"dimensionless level for the whole demonstration.",
                "Its own synthesis, consumption, transport and regulation are outside this slice.",
            ),
            dropped_terms=(f"d[{item.species_id}]/dt",),
            validity_domain=(
                "synthetic structural demonstration only; no biological buffering range, "
                "flux or concentration claim"
            ),
            tolerance="not estimated",
            units={item.species_id: item.unit},
        ))
    return tuple(records)


def g1_buffer_closures(
    species: Sequence[BufferedSpecies],
    buffer_levels: Mapping[str, Any] | None = None,
) -> tuple[ClosureSpec, ...]:
    """Return one ``fixed_parameter`` closure per explicit buffered species."""

    levels = _validated_buffer_levels(species, buffer_levels)
    closures = []
    for item in species:
        closures.append(ClosureSpec(
            closure_id=f"close-buffer-{item.species_id}",
            target_port_ref=PortRef(
                G1_MODULE_ID, f"buffer-{item.species_id}", G1_MODULE_VERSION,
            ),
            mode=ClosureMode.FIXED_PARAMETER,
            value_or_input_ref=MappingProxyType({
                "value": levels[item.species_id],
                "unit": item.unit,
                "role": "declared fixed buffered cofactor level",
                "approximation_id": item.approximation_id,
            }),
            unit=item.unit,
            approximation_ref=item.approximation_id,
            evidence_refs=({"id": G1_STRUCTURE_EVIDENCE_ID},),
        ))
    return tuple(closures)


# ---------------------------------------------------------------------------
# Independent synthetic kinetic overlays


def _channel_id(reaction: RheaReaction, projection: RheaPathwayProjection) -> str:
    def _single(participants: Sequence[Any], side: str) -> str:
        dynamic = [
            participant for participant in participants
            if participant.chebi_id in projection.canonical_by_chebi
        ]
        if len(dynamic) != 1:
            _fail(
                "E-CAP-001", f"/reactions/{reaction.reaction_id}/{side}",
                "exactly one mapped dynamic participant", tuple(item.chebi_id for item in dynamic),
            )
        canonical = projection.canonical_by_chebi[dynamic[0].chebi_id]
        return _state_id(canonical)

    return f"{_single(reaction.reactants, 'reactants')}_to_{_single(reaction.products, 'products')}"


def _overlay_for_reaction(
    reaction: RheaReaction,
    projection: RheaPathwayProjection,
    channel_id: str,
) -> KineticOverlay:
    parameter_id = f"rate_{channel_id}"
    factor_nodes: list[tuple[str, int]] = []
    nodes = []
    seen: set[str] = set()
    for participant in reaction.reactants:
        canonical = projection.canonical_by_chebi.get(participant.chebi_id)
        species_id = (
            _state_id(canonical) if canonical is not None
            else _buffer_species_id(participant.chebi_id)
        )
        if species_id in seen:
            _fail(
                "E-SCHEMA-001", f"/reactions/{reaction.reaction_id}/reactants",
                "one distinct factor per reactant", species_id,
            )
        seen.add(species_id)
        nodes.append(state(species_id, species_id, domain="nonnegative", unit="1"))
        factor_nodes.append((species_id, participant.coefficient))
    nodes.append(parameter(parameter_id, parameter_id, domain="nonnegative", unit="1/s"))
    dependencies = [parameter_id]
    for species_id, coefficient in factor_nodes:
        if coefficient == 1:
            dependencies.append(species_id)
        else:
            power_id = f"{species_id}_power_{coefficient}"
            nodes.append(pow(power_id, species_id, coefficient, unit="1"))
            dependencies.append(power_id)
    output_id = f"v_{channel_id}"
    nodes.append(mul(output_id, *dependencies, unit="1/s"))
    rate_dag = RateDAG(
        tuple(nodes), output_id,
        metadata=MappingProxyType({
            "data_role": "synthetic_kinetic_overlay",
            "reaction_id": reaction.reaction_id,
            "rate_law": "declared_power_law_mass_action",
            "rate_factors": tuple(item[0] for item in factor_nodes),
            "database_kinetic_parameters": (),
            "not_real_kinetics": True,
        }),
    )
    evidence = EvidenceRecord(
        evidence_id=f"kinetic-overlay-{_slug(reaction.reaction_id)}-v1",
        source="Cytoweave Stage G1 executable contract",
        version="1",
        evidence_level="synthetic_kinetic_assumption",
        context_refs=({"id": G1_STRUCTURE_EVIDENCE_ID},),
        statement=(
            "Declared power-law demonstration rate over Rhea reactant species only. "
            "Rhea and UniProt supply structure and enzyme evidence; no kcat, Km, flux "
            "or measured rate is supplied or endorsed."
        ),
        metadata=MappingProxyType({
            "reaction_id": reaction.reaction_id,
            "rate_dag_digest": rate_dag.digest,
            "independent_parameter": parameter_id,
        }),
    )
    return KineticOverlay(
        overlay_id=f"overlay-{channel_id}-v1",
        reaction_id=reaction.reaction_id,
        reaction_version=f"{reaction.master_id}@{projection.release}",
        rate_dag=rate_dag,
        parameters=(ParameterSpec(
            parameter_id, "1/s", "nonnegative", trainable=False, bounds=(0.0, None),
        ),),
        evidence=evidence,
        assumption=(
            "Declared power-law mass action over the Rhea reactant dynamic and buffered "
            "species; the rate constant is an arbitrary declared demonstration value "
            "bound explicitly at ProblemSpec binding time. Buffered products do not "
            "enter the forward rate. No biological kinetic validity is claimed."
        ),
    )


def g1_kinetic_overlays(
    projection: RheaPathwayProjection,
) -> tuple[KineticOverlay, ...]:
    """Return one independent synthetic overlay per selected Rhea reaction."""

    if not isinstance(projection, RheaPathwayProjection):
        _fail("E-SCHEMA-001", "/projection", "RheaPathwayProjection", type(projection).__name__)
    overlays = tuple(
        _overlay_for_reaction(reaction, projection, _channel_id(reaction, projection))
        for reaction in projection.reactions
    )
    validate_g1_kinetic_overlays(projection, overlays)
    return overlays


def validate_g1_kinetic_overlays(
    projection: RheaPathwayProjection,
    overlays: Sequence[KineticOverlay],
) -> None:
    """Enforce one independent, non-numerical, synthetic overlay per reaction.

    The gate verifies coverage, per-reaction identity, node vocabulary,
    reactant-derived rate factors, explicit rate parameters and synthetic
    evidence.  A database-provided numeric rate, a shared parameter, or a
    missing overlay is blocked.
    """

    if not isinstance(projection, RheaPathwayProjection):
        _fail("E-SCHEMA-001", "/projection", "RheaPathwayProjection", type(projection).__name__)
    if any(not isinstance(item, KineticOverlay) for item in overlays):
        _fail("E-SCHEMA-001", "/kinetic_overlays", "KineticOverlay entries", ())
    expected = {reaction.reaction_id: reaction for reaction in projection.reactions}
    seen_reactions: set[str] = set()
    seen_overlays: set[str] = set()
    seen_parameters: set[str] = set()
    for overlay in overlays:
        base = f"/kinetic_overlays/{overlay.overlay_id}"
        reaction = expected.get(overlay.reaction_id)
        if reaction is None:
            _fail("E-REF-001", base + "/reaction_id", "selected Rhea reaction", overlay.reaction_id)
        if overlay.reaction_id in seen_reactions:
            _fail("E-SOURCE-003", base, "exactly one overlay per reaction", overlay.reaction_id)
        seen_reactions.add(overlay.reaction_id)
        if overlay.overlay_id in seen_overlays:
            _fail("E-SCHEMA-001", base, "unique overlay ID", overlay.overlay_id)
        seen_overlays.add(overlay.overlay_id)
        expected_version = f"{reaction.master_id}@{projection.release}"
        if overlay.reaction_version != expected_version:
            _fail(
                "E-SOURCE-002", base + "/reaction_version", expected_version, overlay.reaction_version,
            )
        channel_id = _channel_id(reaction, projection)
        if overlay.overlay_id != f"overlay-{channel_id}-v1":
            _fail(
                "E-REF-001", base, f"overlay-{channel_id}-v1", overlay.overlay_id,
            )
        if len(overlay.parameters) != 1:
            _fail(
                "E-CAP-001", base + "/parameters",
                "exactly one independent rate parameter", len(overlay.parameters),
            )
        rate_parameter = overlay.parameters[0]
        parameter_id = f"rate_{channel_id}"
        if not isinstance(rate_parameter, ParameterSpec) or rate_parameter.id != parameter_id:
            _fail("E-REF-001", base + "/parameters", parameter_id, rate_parameter)
        if parameter_id in seen_parameters:
            _fail(
                "E-SOURCE-003", base + "/parameters",
                "a distinct rate parameter per selected reaction", parameter_id,
            )
        seen_parameters.add(parameter_id)
        if rate_parameter.unit != "1/s" or rate_parameter.domain != "nonnegative":
            _fail(
                "E-UNIT-001", base + "/parameters", {"unit": "1/s", "domain": "nonnegative"},
                {"unit": rate_parameter.unit, "domain": rate_parameter.domain},
            )
        if rate_parameter.trainable:
            _fail(
                "E-CAP-001", base + "/parameters/trainable",
                "non-trainable G1 declaration (fitting is a G2 concern)", True,
            )
        if rate_parameter.prior is not None:
            _fail("E-CAP-001", base + "/parameters/prior", "no prior in the structure slice", rate_parameter.prior)
        if rate_parameter.bounds != (0.0, None):
            _fail("E-NUM-001", base + "/parameters/bounds", (0.0, None), rate_parameter.bounds)
        evidence = overlay.evidence
        if not isinstance(evidence, EvidenceRecord):
            _fail("E-SCHEMA-001", base + "/evidence", "EvidenceRecord", type(evidence).__name__)
        if evidence.evidence_level != "synthetic_kinetic_assumption":
            _fail(
                "E-CAP-001", base + "/evidence/evidence_level",
                "synthetic_kinetic_assumption", evidence.evidence_level,
            )
        if not evidence.source or not evidence.statement or not overlay.assumption:
            _fail("E-SCHEMA-001", base, "explicit synthetic-kinetics evidence and assumption", ())
        _validate_overlay_dag(overlay, reaction, projection, channel_id, parameter_id, base)
    missing = tuple(sorted(set(expected) - seen_reactions))
    if missing:
        _fail("E-REF-001", "/kinetic_overlays", "an independent overlay for every selected reaction", missing)
    if len(overlays) != len(expected):
        _fail("E-SCHEMA-001", "/kinetic_overlays", len(expected), len(overlays))


def _validate_overlay_dag(
    overlay: KineticOverlay,
    reaction: RheaReaction,
    projection: RheaPathwayProjection,
    channel_id: str,
    parameter_id: str,
    base: str,
) -> None:
    dag = overlay.rate_dag
    if not isinstance(dag, RateDAG):
        _fail("E-SCHEMA-001", base + "/rate_dag", "RateDAG", type(dag).__name__)
    allowed_ops = frozenset({"state", "parameter", "pow", "mul"})
    for node in dag.nodes:
        if node.op not in allowed_ops:
            _fail(
                "E-CAP-001", base + f"/rate_dag/nodes/{node.id}",
                "only explicit reactant states, declared parameters and arithmetic",
                node.op,
                remedy="No numeric rate constant, database rate, input, context or time term in G1.",
            )
    state_names = [node.params["name"] for node in dag.nodes if node.op == "state"]
    expected_factors = []
    for participant in reaction.reactants:
        canonical = projection.canonical_by_chebi.get(participant.chebi_id)
        species_id = (
            _state_id(canonical) if canonical is not None
            else _buffer_species_id(participant.chebi_id)
        )
        expected_factors.append((species_id, participant.coefficient))
    if sorted(state_names) != sorted(name for name, _ in expected_factors):
        _fail(
            "E-REF-001", base + "/rate_dag/state",
            sorted(name for name, _ in expected_factors), sorted(state_names),
        )
    for node in dag.nodes:
        if node.op == "state":
            if node.params.get("domain") != "nonnegative" or node.unit != "1":
                _fail(
                    "E-STATE-001", base + f"/rate_dag/nodes/{node.id}",
                    {"domain": "nonnegative", "unit": "1"},
                    {"domain": node.params.get("domain"), "unit": node.unit},
                )
    parameter_ids = [node.params["name"] for node in dag.nodes if node.op == "parameter"]
    if parameter_ids != [parameter_id]:
        _fail("E-REF-001", base + "/rate_dag/parameter", (parameter_id,), tuple(parameter_ids))
    output = dag.output_node
    if output.op != "mul" or output.unit != "1/s":
        _fail(
            "E-UNIT-001", base + "/rate_dag/output",
            {"op": "mul", "unit": "1/s"}, {"op": output.op, "unit": output.unit},
        )
    expected_dependencies = [parameter_id]
    for species_id, coefficient in expected_factors:
        expected_dependencies.append(
            species_id if coefficient == 1 else f"{species_id}_power_{coefficient}"
        )
    if list(output.dependencies) != expected_dependencies:
        _fail(
            "E-REF-001", base + "/rate_dag/output/dependencies",
            tuple(expected_dependencies), tuple(output.dependencies),
        )
    for species_id, coefficient in expected_factors:
        if coefficient == 1:
            continue
        matches = [
            node for node in dag.nodes
            if node.id == f"{species_id}_power_{coefficient}"
        ]
        if (
            len(matches) != 1
            or matches[0].op != "pow"
            or list(matches[0].dependencies) != [species_id]
            or matches[0].params.get("exponent") != coefficient
        ):
            _fail(
                "E-REF-001", base + f"/rate_dag/nodes/{species_id}_power_{coefficient}",
                "pow node over the declared reactant", coefficient,
            )
    try:
        if not compatible(parse_unit(output.unit), "1/time"):
            _fail("E-UNIT-001", base + "/rate_dag/output/unit", "1/time", output.unit)
    except (UnitParseError, TypeError, ValueError) as error:
        _fail("E-UNIT-001", base + "/rate_dag/output/unit", "parseable rate unit", output.unit)
    if not channel_id or not dag.output.startswith("v_"):
        _fail("E-SCHEMA-001", base + "/rate_dag/output", "declared velocity output", dag.output)


# ---------------------------------------------------------------------------
# Module and assembly


def _reaction_evidence(
    reaction: RheaReaction,
    projection: RheaPathwayProjection,
    overlay: KineticOverlay,
) -> Mapping[str, Any]:
    return MappingProxyType({
        "source": "Rhea",
        "release": projection.release,
        "snapshot_digest": projection.snapshot_digest,
        "reaction_id": reaction.reaction_id,
        "master_id": reaction.master_id,
        "direction": reaction.direction,
        "equation": reaction.equation,
        "source_url": reaction.source_url,
        "enzymes": tuple(
            MappingProxyType({
                "accession": enzyme.accession,
                "entry_version": enzyme.entry_version,
                "gene": enzyme.gene,
                "protein_name": enzyme.protein_name,
                "review_status": enzyme.review_status,
                "taxon_id": enzyme.taxon_id,
                "organism": enzyme.organism,
                "evidence_codes": enzyme.evidence_codes,
            })
            for enzyme in reaction.enzymes
        ),
        "kinetic_overlay_id": overlay.overlay_id,
        "rate_source": "independent_synthetic_overlay",
        "database_kinetic_parameters": (),
    })


def _module_entities(
    projection: RheaPathwayProjection,
    species: Sequence[BufferedSpecies],
) -> tuple[EntitySpec, ...]:
    entities = []
    dynamic_chebi = {
        canonical: chebi for chebi, canonical in projection.canonical_by_chebi.items()
    }
    for analyte, state_id in G1_STATE_IDS:
        entities.append(EntitySpec(
            state_id,
            "metabolite",
            name=analyte,
            compartment=G1_COMPARTMENT,
            metadata=MappingProxyType({
                "external_ids": MappingProxyType({
                    "chebi": dynamic_chebi[analyte],
                    "rhea_analyte": analyte,
                }),
                "rhea_reaction_ids": tuple(
                    reaction.reaction_id for reaction in projection.reactions
                    if any(
                        participant.chebi_id == dynamic_chebi[analyte]
                        for participant in reaction.reactants + reaction.products
                    )
                ),
                "slice_role": "dynamic_state",
            }),
        ))
    for item in species:
        entities.append(EntitySpec(
            item.species_id,
            "buffered_cofactor",
            name=item.name,
            compartment=G1_COMPARTMENT,
            metadata=MappingProxyType({
                "external_ids": MappingProxyType({"chebi": item.chebi_id}),
                "rhea_reaction_ids": item.reaction_ids,
                "slice_role": "explicit_fixed_buffer",
                "approximation_id": item.approximation_id,
            }),
        ))
    return tuple(entities)


def _module_ports(species: Sequence[BufferedSpecies]) -> tuple[PortSpec, ...]:
    return tuple(
        PortSpec(
            port_id=f"buffer-{item.species_id}",
            role=PortRole.ACCEPTOR,
            semantics=PortSemantics.STATE,
            variable_refs=(item.species_id,),
            axes=(),
            shape=(),
            unit=item.unit,
            domain="nonnegative_real",
            owner=G1_OWNER,
            time_semantics=TimeSemantics.PHYSICAL,
            space_semantics=MappingProxyType({"kind": "well_mixed", "compartment": G1_COMPARTMENT}),
            closure=PortClosure.REQUIRED,
        )
        for item in species
    )


def _module(
    projection: RheaPathwayProjection,
    species: Sequence[BufferedSpecies],
    overlays: Sequence[KineticOverlay],
    conservation_matrix: tuple[tuple[float, ...], ...],
    state_ids: tuple[str, ...],
) -> PathwayModuleSpec:
    overlay_by_reaction = {item.reaction_id: item for item in overlays}
    state_variables = tuple(
        VariableSpec(state_id, state_id, "state", G1_OWNER, (), (), "1", "nonnegative_real")
        for state_id in state_ids
    )
    buffer_variables = tuple(
        VariableSpec(item.species_id, item.species_id, "external", G1_OWNER, (), (), item.unit,
                     "nonnegative_real")
        for item in species
    )
    variables = state_variables + buffer_variables
    entities = _module_entities(projection, species)
    channel_ids: list[str] = []
    channels: list[ReactionSpec] = []
    parameters: list[ParameterSpec] = []
    for reaction in projection.reactions:
        overlay = overlay_by_reaction[reaction.reaction_id]
        channel_id = _channel_id(reaction, projection)
        channel_ids.append(channel_id)

        def _side(participants: Sequence[Any]) -> dict[str, int]:
            result: dict[str, int] = {}
            for participant in participants:
                canonical = projection.canonical_by_chebi.get(participant.chebi_id)
                if canonical is None:
                    continue
                state_id = _state_id(canonical)
                result[state_id] = participant.coefficient
            return result

        channels.append(ReactionSpec(
            id=channel_id,
            reactants=_side(reaction.reactants),
            products=_side(reaction.products),
            rate_dag=overlay.rate_dag,
            compartment=G1_COMPARTMENT,
            evidence=_reaction_evidence(reaction, projection, overlay),
            provenance=(
                MappingProxyType({
                    "source": "Rhea",
                    "release": projection.release,
                    "snapshot_digest": projection.snapshot_digest,
                    "reaction_id": reaction.reaction_id,
                    "master_id": reaction.master_id,
                    "equation": reaction.equation,
                }),
                MappingProxyType({
                    "stage": "G1",
                    "kinetic_overlay_id": overlay.overlay_id,
                    "rate_law": "declared synthetic power-law mass action",
                    "real_kinetics_claimed": False,
                }),
            ),
        ))
        parameters.extend(overlay.parameters)

    conservation = linear_conservation(
        "pyrimidine_conservation",
        conservation_matrix,
        hardness="HARD",
        scope=MappingProxyType({
            "variables": state_ids,
            "channels": tuple(channel_ids),
            "invariant": "each state carries exactly one uracil moiety",
        }),
        stage="TRAJECTORY",
        requires=("trajectory",),
        tolerance=G1_CONSERVATION_TOLERANCE,
        provenance=MappingProxyType({
            "version": "1",
            "evidence": "declared one-uracil-per-state pyrimidine carrier invariant",
            "certificate": "C S = 0 recomputed against the fixed Rhea stoichiometry",
            "scope_limit": (
                "reaction stoichiometry plus the declared trajectory only; buffered "
                "cofactors are fixed constants and are not part of the invariant"
            ),
        }),
        scale=1.0,
        unit="1",
        sampling="all supplied trajectory times",
        reduction="sum_of_squares",
    )
    positive = positivity(
        "nonnegative_pyrimidines",
        hardness="HARD",
        variables=state_ids,
        scope=MappingProxyType({"variables": state_ids}),
        stage="TRAJECTORY",
        requires=("trajectory", "propensities"),
        tolerance=0.0,
        provenance=MappingProxyType({
            "version": "1",
            "evidence": "declared non-negative concentration domain for the four states",
        }),
        scale=1.0,
        unit="1",
        sampling="all supplied states",
        reduction="sum_of_squares",
    )
    constraints = (conservation, positive)
    model = ModelSpec(
        blocks=(ModelBlock(
            G1_OWNER,
            variables=tuple(item.id for item in variables),
            contributions=tuple(channel_ids),
            constraints=tuple(item.id for item in constraints),
            provenance=(MappingProxyType({"stage": "G1", "slice": G1_MODULE_ID}),),
        ),),
        entities=entities,
        variables=variables,
        parameters=tuple(parameters),
        channels=tuple(channels),
        constraints=constraints,
        state_order=tuple(state_ids),
        channel_order=tuple(channel_ids),
        provenance=(MappingProxyType({
            "operation": "stage_g1_rhea_slice",
            "rhea_release": projection.release,
            "uniprot_release": projection.release,
            "snapshot_digest": projection.snapshot_digest,
            "map_digest": projection.map_digest,
            "projection_digest": projection.projection_digest,
            "context_taxon_id": projection.context_taxon_id,
            "rate_source": "independent_synthetic_overlays",
            "database_kinetic_parameters": (),
            "buffered_species": tuple(item.species_id for item in species),
            "buffered_species_approximations": tuple(
                item.approximation_id for item in species
            ),
            "conservation_matrix": conservation_matrix,
            "conservation_max_drift": G1_CONSERVATION_MAX_DRIFT,
            "real_kinetics_claimed": False,
            "calibrated": False,
        }),),
    )
    requirements = (
        RequirementSpec(
            requirement_id="drosophila-melanogaster-context",
            kind=RequirementKind.CONTEXT,
            target_ref="organism_ref",
            expected={"id": f"taxon:{projection.context_taxon_id}"},
            evidence_refs=({"id": G1_STRUCTURE_EVIDENCE_ID},),
            required=True,
        ),
    ) + tuple(
        RequirementSpec(
            requirement_id=f"{item.species_id}-buffer-closed",
            kind=RequirementKind.PORT,
            target_ref=f"buffer-{item.species_id}",
            expected="closed",
            required=True,
        )
        for item in species
    )
    evidence = (
        EvidenceRecord(
            evidence_id=G1_STRUCTURE_EVIDENCE_ID,
            source="Rhea",
            version=projection.release,
            evidence_level="curated_reaction_structure_and_uniprot_enzyme_evidence",
            context_refs=({"id": f"taxon:{projection.context_taxon_id}"},),
            statement=(
                f"Fixed left-to-right Rhea {projection.release} reactions with exact UniProt "
                "enzyme evidence for Drosophila melanogaster (taxon 7227). Structure and "
                "enzyme annotation only; no rate parameters."
            ),
            metadata=MappingProxyType({
                "release": projection.release,
                "snapshot_digest": projection.snapshot_digest,
                "map_digest": projection.map_digest,
                "reaction_ids": tuple(item.reaction_id for item in projection.reactions),
                "taxon_ids": tuple(sorted({
                    enzyme.taxon_id
                    for item in projection.reactions for enzyme in item.enzymes
                })),
                "kinetic_parameters_supplied": (),
            }),
        ),
        EvidenceRecord(
            evidence_id=G1_SYNTHETIC_KINETICS_EVIDENCE_ID,
            source="Cytoweave Stage G1 executable contract",
            version="1",
            evidence_level="synthetic_kinetic_assumption",
            context_refs=({"id": G1_STRUCTURE_EVIDENCE_ID},),
            statement=(
                "Every selected reaction has an independent synthetic power-law overlay. "
                "Rate constants are arbitrary declared demonstration values; no kcat, Km, "
                "flux or measured rate is claimed."
            ),
            metadata=MappingProxyType({
                "overlay_ids": tuple(item.overlay_id for item in overlays),
                "database_kinetic_parameters": (),
                "real_kinetics_claimed": False,
            }),
        ),
    ) + tuple(item.evidence for item in overlays)
    return PathwayModuleSpec(
        spec_version="1.0",
        module_id=G1_MODULE_ID,
        module_version=G1_MODULE_VERSION,
        kind=PathwayKind.METABOLISM,
        model=model,
        ports=_module_ports(species),
        requirements=requirements,
        entity_map_ref=MappingProxyType({
            "version": f"{G1_MODULE_ID}-entities-v1",
            "source": "Rhea",
            "release": projection.release,
            "snapshot_digest": projection.snapshot_digest,
            "map_digest": projection.map_digest,
            "projection_digest": projection.projection_digest,
            "mapped_analytes": projection.mapped_analytes,
            "unmapped_analytes": projection.unmapped_analytes,
            "pathway_refs": ({"id": G1_MODULE_ID},),
        }),
        evidence=evidence,
        validation=MappingProxyType({
            "status": "synthetic_structure_slice",
            "equation_form": "continuous_well_mixed_ode",
            "rate_source": "independent_synthetic_overlays",
            "database_kinetic_parameters": (),
            "buffered_species": tuple(item.species_id for item in species),
            "conservation": MappingProxyType({
                "invariant": "pyrimidine_sum",
                "states": state_ids,
                "max_drift": G1_CONSERVATION_MAX_DRIFT,
                "tolerance": dict(G1_CONSERVATION_TOLERANCE),
            }),
            "real_kinetics_claimed": False,
            "calibrated": False,
        }),
        provenance=(MappingProxyType({
            "provenance_id": "stage-g1-rhea-source",
            "source": "Rhea + Cytoweave Stage G1 contract",
            "version": "1",
            "snapshot_digest": projection.snapshot_digest,
            "projection_digest": projection.projection_digest,
        }),),
    )


def g1_buffered_module(
    projection: RheaPathwayProjection | None = None,
) -> PathwayModuleSpec:
    """Build the four-state Rhea module with explicit buffered-species ports."""

    projection = load_g1_rhea_projection() if projection is None else projection
    species = g1_buffered_species(projection)
    overlays = g1_kinetic_overlays(projection)
    conservation = g1_conservation_matrix(projection)
    state_ids = tuple(item[1] for item in G1_STATE_IDS)
    return _module(projection, species, overlays, conservation, state_ids)


def g1_context(projection: RheaPathwayProjection | None = None) -> ContextProfile:
    """Return the pinned Drosophila structural context with explicit unknowns."""

    projection = load_g1_rhea_projection() if projection is None else projection
    taxon_id = projection.context_taxon_id
    return ContextProfile(
        context_id="rhea-dme-pyrimidine-context",
        organism_ref={"id": f"taxon:{taxon_id}"},
        cell_type_ref=unknown_ref("Rhea reaction structure does not identify a cell type"),
        tissue_ref=unknown_ref("the pinned snapshot does not establish a tissue"),
        developmental_stage_ref=unknown_ref("the pinned snapshot does not establish a stage"),
        disease_state_ref=unknown_ref("the pinned snapshot does not establish a disease state"),
        culture_condition_ref=unknown_ref("the pinned snapshot does not establish culture conditions"),
        compartments=({"id": G1_COMPARTMENT},),
        evidence_refs=({"id": G1_STRUCTURE_EVIDENCE_ID},),
        provenance=({"provenance_id": "stage-g1-context", "source": "Rhea", "version": "1"},),
    )


def g1_focus(projection: RheaPathwayProjection | None = None) -> FocusSpec:
    """Return the ODE/well-mixed focus with only declared structural claims."""

    projection = load_g1_rhea_projection() if projection is None else projection
    module = g1_buffered_module(projection)
    return FocusSpec(
        focus_id="rhea-dme-pyrimidine-4state-ode",
        pathway_refs=({"id": G1_MODULE_ID},),
        entity_refs=tuple({"id": item.id} for item in module.model.entities if item.id in {
            state_id for _, state_id in G1_STATE_IDS
        }),
        reaction_refs=tuple({"id": item.id} for item in module.model.channels),
        compartments=(G1_COMPARTMENT,),
        dynamic_layers=("ODE",),
        time_regime="transient",
        space_regime="well_mixed",
        intended_claims=G1_DECLARED_CLAIMS,
    )


def g1_rhea_plan(
    projection: RheaPathwayProjection | None = None,
    *,
    buffer_levels: Mapping[str, Any] | None = None,
) -> AssemblyPlan:
    """Declare and validate the E0 assembly plan for the G1 slice."""

    projection = load_g1_rhea_projection() if projection is None else projection
    species = g1_buffered_species(projection)
    levels = _validated_buffer_levels(species, buffer_levels)
    return plan_assembly(
        modules=(g1_buffered_module(projection),),
        context=g1_context(projection),
        focus=g1_focus(projection),
        selections=(ModuleSelection(G1_MODULE_ID, G1_MODULE_VERSION),),
        closures=g1_buffer_closures(species, levels),
        approximations=g1_buffer_approximations(species),
        plan_id="stage-g1-rhea-pyrimidine-buffered-ode",
    )


def g1_assembly(
    projection: RheaPathwayProjection | None = None,
    *,
    buffer_levels: Mapping[str, Any] | None = None,
) -> G1RheaSlice:
    """Assemble the G1 slice and return every declaration plus the model."""

    projection = load_g1_rhea_projection() if projection is None else projection
    species = g1_buffered_species(projection)
    levels = _validated_buffer_levels(species, buffer_levels)
    overlays = g1_kinetic_overlays(projection)
    conservation = g1_conservation_matrix(projection)
    state_ids = tuple(item[1] for item in G1_STATE_IDS)
    approximations = g1_buffer_approximations(species)
    plan = g1_rhea_plan(projection, buffer_levels=levels)
    assembly = assemble_pathways(plan)
    return G1RheaSlice(
        projection=projection,
        module=plan.modules[0],
        overlays=overlays,
        buffered_species=species,
        approximations=approximations,
        buffer_levels=MappingProxyType(levels),
        conservation_matrix=conservation,
        plan=plan,
        assembly=assembly,
    )


# ---------------------------------------------------------------------------
# Problem binding


def declared_rate_bindings(slice_or_module: G1RheaSlice | PathwayModuleSpec) -> Mapping[str, float]:
    """Return the arbitrary declared demonstration values for every rate parameter.

    There is deliberately no database default: every declared rate parameter must
    be covered here (or supplied by the caller) before a problem can be bound.
    """

    if isinstance(slice_or_module, G1RheaSlice):
        model = slice_or_module.model
    elif isinstance(slice_or_module, PathwayModuleSpec):
        model = slice_or_module.model
    else:
        _fail("E-SCHEMA-001", "/slice", "G1RheaSlice or PathwayModuleSpec", type(slice_or_module).__name__)
    bindings: dict[str, float] = {}
    for item in model.parameters:
        local_id = item.id.rsplit(":", 1)[-1]
        if local_id not in G1_DECLARED_RATE_VALUES:
            _fail(
                "E-REF-001", f"/parameters/{item.id}",
                "a declared synthetic demonstration value; database rates never supply defaults",
                local_id,
            )
        bindings[item.id] = _finite_positive(
            G1_DECLARED_RATE_VALUES[local_id], f"/parameters/{item.id}",
        )
    if not bindings:
        _fail("E-SCHEMA-001", "/parameters", "declared overlay rate parameters", {})
    return MappingProxyType(bindings)


def _default_output_grid(t0: float, t1: float) -> tuple[float, ...]:
    return tuple(t0 + (t1 - t0) * index / (G1_DEFAULT_OUTPUT_SLICES - 1)
                 for index in range(G1_DEFAULT_OUTPUT_SLICES))


def g1_problem(
    slice_: G1RheaSlice,
    *,
    rate_bindings: Mapping[str, Any] | None = None,
    initial: Mapping[str, Any] | None = None,
    time_span: Sequence[float] | None = None,
    output_grid: Sequence[float] | None = None,
) -> ProblemSpec:
    """Bind the assembled slice into a validated ODE ``ProblemSpec``.

    ``rate_bindings`` is mandatory: Rhea/UniProt cannot supply a numeric rate.
    ``initial`` is keyed by local state IDs (``UMP``, ``UDP``, ``UTP``,
    ``UDP_glucose``); the binding maps them onto the assembled namespace.
    """

    if not isinstance(slice_, G1RheaSlice):
        _fail("E-SCHEMA-001", "/slice", "G1RheaSlice", type(slice_).__name__)
    if rate_bindings is None:
        _fail(
            "E-REF-001", "/rate_bindings",
            "explicit rate bindings; no database or module default supplies a rate",
            None, stage="problem",
            remedy="Call declared_rate_bindings(slice) for the arbitrary demonstration values.",
        )
    if not isinstance(rate_bindings, Mapping):
        _fail(
            "E-SCHEMA-001", "/rate_bindings", "parameter-ID to value mapping",
            type(rate_bindings).__name__, stage="problem",
        )
    if initial is None:
        initial = dict(G1_DEFAULT_INITIAL)
    if not isinstance(initial, Mapping):
        _fail("E-SCHEMA-001", "/initial", "mapping of local state IDs to values", type(initial).__name__,
              stage="problem")
    span = tuple(G1_DEFAULT_TIME_SPAN) if time_span is None else tuple(time_span)
    if len(span) != 2 or not all(
        isinstance(item, numbers.Real) and not isinstance(item, bool) and math.isfinite(float(item))
        for item in span
    ) or float(span[0]) >= float(span[1]):
        _fail("E-TIME-001", "/time_span", "finite (t0, t1) with t0 < t1", span, stage="problem")
    span = (float(span[0]), float(span[1]))
    grid = _default_output_grid(*span) if output_grid is None else tuple(float(item) for item in output_grid)
    model = slice_.model
    local_by_global = {
        global_id: global_id.rsplit(":", 1)[-1] for global_id in model.state_order
    }
    expected_local = set(local_by_global.values())
    unknown = set(initial) - expected_local
    missing = expected_local - set(initial)
    if unknown or missing:
        _fail(
            "E-SCHEMA-001", "/initial",
            {"local_state_ids": sorted(expected_local)},
            {"unknown": sorted(unknown), "missing": sorted(missing)}, stage="problem",
        )
    x0 = {
        global_id: _finite_nonnegative(initial[local], f"/initial/{local}")
        for global_id, local in local_by_global.items()
    }
    return bind_problem(
        model,
        dict(rate_bindings),
        StateInitial(x0),
        span,
        {},
        {},
        MappingProxyType({
            "stage": "G1",
            "data_role": "synthetic_structural_demonstration",
            "is_experimental_data": False,
            "calibrated": False,
            "real_kinetics_claimed": False,
            "rate_binding_role": "arbitrary_declared_demonstration",
            "conservation_max_drift": G1_CONSERVATION_MAX_DRIFT,
        }),
        (),
        slice_.approximations,
        grid,
    )


# ---------------------------------------------------------------------------
# Conservation check and one-call demonstration


def _trajectory(result: Any, model: ModelSpec) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(result, Mapping):
        raw_states = result.get("states", result.get("x"))
        raw_times = result.get("times", result.get("time"))
    else:
        raw_states = getattr(result, "states", None)
        raw_times = getattr(result, "time", getattr(result, "times", None))
    if raw_states is None or raw_times is None:
        _fail("E-REF-001", "/result", "trajectory with states and times", type(result).__name__)
    states = np.asarray(raw_states, dtype=float)
    times = np.asarray(raw_times, dtype=float)
    if states.ndim != 2 or states.shape != (len(times), len(model.state_order)):
        _fail(
            "E-STATE-001", "/result/states",
            (len(times), len(model.state_order)), states.shape,
        )
    return times, states


def g1_conservation_check(
    compiled: Any,
    result: Any,
    *,
    allowed_drift: float = G1_CONSERVATION_MAX_DRIFT,
) -> G1ConservationCheck:
    """Check the preregistered pyrimidine drift and all HARD constraints.

    ``evaluate_constraints`` supplies the structural ``C S = 0`` evidence; this
    function independently recomputes the trajectory pyrimidine sum and rejects
    drift above the preregistered tolerance.  Nothing here can turn a failed or
    untestable HARD constraint into a pass.
    """

    if not isinstance(allowed_drift, numbers.Real) or isinstance(allowed_drift, bool) or not math.isfinite(
        float(allowed_drift)
    ) or float(allowed_drift) <= 0:
        _fail("E-NUM-001", "/allowed_drift", "finite positive drift tolerance", allowed_drift)
    allowed = float(allowed_drift)
    problem = getattr(compiled, "problem", None)
    if not isinstance(problem, ProblemSpec):
        _fail("E-SCHEMA-001", "/compiled", "compiled ProblemSpec", type(compiled).__name__)
    model = problem.model
    conservation = [
        item for item in model.constraints if item.kind == "linear_conservation"
    ]
    if len(conservation) != 1:
        _fail(
            "E-REF-001", "/model/constraints",
            "exactly one declared linear_conservation constraint",
            tuple(item.id for item in conservation),
        )
    spec = conservation[0]
    report = evaluate_constraints(compiled, result)
    residual = report.by_id(spec.id)
    positive = [item for item in model.constraints if item.kind == "positivity"]
    positivity_status = (
        TestStatus.PASS if not positive else report.by_id(positive[0].id).status
    )
    matrix = np.asarray(spec.semantics["C"], dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != 1 or matrix.shape[1] != len(model.state_order):
        _fail(
            "E-SCHEMA-001", "/model/constraints/C",
            "one finite row with one column per assembled state", matrix.shape,
        )
    structural = matrix @ np.asarray(state_change_matrix(model), dtype=float)
    structural_max = float(np.max(np.abs(structural))) if structural.size else 0.0
    times, states = _trajectory(result, model)
    totals = (states @ matrix.T)[:, 0]
    drift = totals - totals[0]
    max_absolute = float(np.max(np.abs(drift))) if drift.size else 0.0
    baseline = float(np.max(np.abs(totals[0])))
    max_relative = max_absolute / baseline if baseline > 0 else max_absolute
    hard_valid = bool(report.valid)
    passed = bool(
        residual.status is TestStatus.PASS
        and positivity_status is TestStatus.PASS
        and hard_valid
        and structural_max == 0.0
        and max_absolute <= allowed
    )
    return G1ConservationCheck(
        constraint_id=spec.id,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        passed=passed,
        constraint_status=residual.status,
        positivity_status=positivity_status,
        hard_report_valid=hard_valid,
        allowed_drift=allowed,
        initial_total=float(totals[0]),
        terminal_total=float(totals[-1]),
        max_absolute_drift=max_absolute,
        max_relative_drift=max_relative,
        structural_max=structural_max,
        n_times=int(len(times)),
        trajectory_totals=tuple(float(item) for item in totals),
        evaluated_times=tuple(float(item) for item in times),
    )


def run_g1_rhea_demonstration(
    *,
    snapshot_path: str | Path | None = None,
    buffer_levels: Mapping[str, Any] | None = None,
    rate_bindings: Mapping[str, Any] | None = None,
    initial: Mapping[str, Any] | None = None,
    time_span: Sequence[float] | None = None,
    output_grid: Sequence[float] | None = None,
) -> G1RheaDemonstration:
    """Execute the declared four-state buffered ODE once and check conservation.

    The executed claims are structural and the preregistered conservation check.
    The rate values are arbitrary declared demonstration values, never estimates.
    """

    projection = load_g1_rhea_projection(snapshot_path)
    slice_ = g1_assembly(projection, buffer_levels=buffer_levels)
    bindings = (
        declared_rate_bindings(slice_)
        if rate_bindings is None
        else MappingProxyType(dict(rate_bindings))
    )
    problem = g1_problem(
        slice_, rate_bindings=bindings, initial=initial, time_span=time_span,
        output_grid=output_grid,
    )
    compiled = compile_backend(problem, "ODE")
    result = simulate(compiled)
    if not isinstance(result, SimulationResult):
        _fail("E-CAP-001", "/result", "single ODE SimulationResult", type(result).__name__)
    check = g1_conservation_check(compiled, result)
    return G1RheaDemonstration(
        slice=slice_,
        problem=problem,
        result=result,
        check=check,
        rate_bindings=bindings,
        rate_binding_role="arbitrary_declared_demonstration",
    )


__all__ = [
    "BufferedSpecies",
    "G1ConservationCheck",
    "G1RheaDemonstration",
    "G1RheaSlice",
    "G1_BUFFER_IDS",
    "G1_CONSERVATION_MAX_DRIFT",
    "G1_CONSERVATION_TOLERANCE",
    "G1_DECLARED_CLAIMS",
    "G1_DECLARED_RATE_VALUES",
    "G1_DEFAULT_BUFFER_LEVELS",
    "G1_DEFAULT_INITIAL",
    "G1_DEFAULT_OUTPUT_SLICES",
    "G1_DEFAULT_TIME_SPAN",
    "G1_DISABLED_CLAIMS",
    "G1_MODULE_ID",
    "G1_MODULE_VERSION",
    "G1_OBSERVED_ANALYTES",
    "G1_RELEASE",
    "G1_SNAPSHOT_DIGEST",
    "G1_STATE_IDS",
    "declared_buffer_levels",
    "declared_rate_bindings",
    "default_g1_rhea_snapshot_path",
    "g1_assembly",
    "g1_buffer_approximations",
    "g1_buffer_closures",
    "g1_buffered_module",
    "g1_buffered_species",
    "g1_conservation_check",
    "g1_conservation_matrix",
    "g1_context",
    "g1_focus",
    "g1_kinetic_overlays",
    "g1_problem",
    "g1_rhea_plan",
    "load_g1_rhea_projection",
    "run_g1_rhea_demonstration",
    "validate_g1_kinetic_overlays",
]
