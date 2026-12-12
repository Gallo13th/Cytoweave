"""Stage O-2 frozen module graphs, graph registries and topological audit.

Design authority: ``docs/design/stage-o-multi-module-pathways.md`` §3 (graph
evidence contract, node/edge registration, module boundaries), §3.3
(completeness gate, crosstalk policy) and §6 (O-2 work package).

This module is the **structure layer** of Stage O.  It freezes four module
graphs before any response column is read and exposes no fitting API:

* the ERK/MAPK module reuses the frozen Stage N-1 module exactly: the same six
  nodes (``EGFR``, ``RAS_GTP``, ``RAF``, ``MEK``, ``ERK``, ``DUSP6``) and the
  same six directed edges (five activation edges plus the negative feedback
  edge ``DUSP6 -| ERK``);
* the PI3K/AKT module declares RTK -> PI3K alpha, the evidence-gated PI3K beta
  branch, the PIP2 -> PIP3 production / PTEN reverse-conversion balance, PIP3
  recruitment of PDK1 and mTORC2 and their joint activation of AKT;
* the CDK4/6-RB1 module declares the Cyclin D / CDK4/6 active complex, p16
  inhibition of that complex, the ``RB_active + RB_phosphorylated =
  RB_available`` pool partition and active-RB inhibition of E2F;
* the DNA-damage/apoptosis module declares separate TOP1/TOP2 poison entries,
  replication stress gated by SLFN11, ATR/CHK1 and ATM/CHK2 checkpoints, the
  checkpoint-stabilised p53 node, the p53 -> p21 arrest arm and the
  p53 -> PUMA -> BAX/BAK -> MOMP -> CASP9 -> CASP3 execution arm with BCL2
  inhibition of MOMP.  No mandatory ``SLFN11 -> p53`` edge is declared.

Every node registers ``id, molecular_state, compartment, unit, inputs,
update_rule``; every edge registers ``source, target, sign, mechanism,
evidence_id, context`` plus the fixed stoichiometric transfer rule.  Each node
input must be consumed by exactly one incoming edge and each edge must be
consumed by exactly one declared node input, so an unregistered edge or an
undeclared dependency is rejected instead of silently defaulted.  Update rules
come from a closed vocabulary with explicit formulas and boundary cases
(``x = s/(s+r)`` with the explicit ``s+r=0 -> 0`` case, bounded products with
zero-factor gates, threshold gates with a declared inequality, and the
``pool_partition`` rule with the ``available=0`` boundary).  Negative feedback
edges must be covered by a declared bounded fixed-point solution rule; the
solver itself belongs to O-3.

Evidence records are design pointers resolved from the pathway entry IDs the
design names (for example ERK ``R-HSA-5673001`` and the PIP2 -> PIP3 reaction
``R-HSA-109699``).  This fixture-only O-2 implementation does **not** claim a
resolved Stage L Reactome snapshot: every record carries
``resolution="design_pointer"`` and ``release="unresolved_design_pointer"``,
and the residual risk is reported.  No citation is fabricated.

Crosstalk candidates (for example ERK -> Cyclin D) are declared closed: every
candidate defaults to ``enabled=False`` and may only be enabled after a
verified evidence record and a pre-registered on/off comparison are supplied.

The module is offline: it imports no network module and writes nothing.  The
committed fixture is owned by :mod:`cytoweave.stage_o_registry`.

Fixed public API: :data:`MODULE_SET`, :data:`MODULES`, :data:`MODULE_MAP`,
:data:`EVIDENCE_RECORDS`, :data:`EVIDENCE_MAP`, :data:`CROSSTALK_CANDIDATES`,
the frozen dataclasses, :func:`audit_module`, :func:`audit_module_set`,
:func:`evaluate_update_rule`, :func:`edge_contribution`,
:func:`drug_occupancy`, :func:`apply_inhibitory_perturbation` and
:func:`apply_poison_perturbation`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
import math
from types import MappingProxyType
import re
from typing import Any

from .errors import contract_fail
from .specs import stable_digest
from . import stage_n_pathways as stage_n


# ---------------------------------------------------------------------------
# Schema identity and declared vocabulary

MODULE_GRAPH_SCHEMA = "cytoweave.stage_o.module_graph/v1"
MODULE_SET_SCHEMA = "cytoweave.stage_o.module_set/v1"
CROSSTALK_SCHEMA = "cytoweave.stage_o.crosstalk/v1"
GRAPH_VERSION = "1.0.0"

#: Frozen module order; the ERK module reuses the Stage N-1 module identifier.
MODULE_IDS: tuple[str, ...] = (
    stage_n.MODULE_ID,
    "pi3k_akt_pathway",
    "cdk4_6_rb1_pathway",
    "dna_damage_apoptosis_pathway",
)

COMPARTMENTS = frozenset(
    {"extracellular", "plasma_membrane", "cytosol", "nucleus", "mitochondrion"}
)

#: Declared compartment transitions for a signalling edge.  Transcriptional
#: induction is separate: a nuclear transcription factor induces a product in
#: another compartment, so the transition check is bypassed for that mechanism.
COMPARTMENT_FLOW: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "extracellular": frozenset({"plasma_membrane"}),
        "plasma_membrane": frozenset({"plasma_membrane", "cytosol"}),
        "cytosol": frozenset(
            {"cytosol", "nucleus", "mitochondrion", "plasma_membrane"}
        ),
        "nucleus": frozenset({"nucleus"}),
        "mitochondrion": frozenset({"mitochondrion", "cytosol"}),
    }
)

NODE_UNITS = frozenset({"dimensionless", "fraction_of_pool"})
NODE_ROLES = frozenset(
    {
        "receptor",
        "gtpase",
        "kinase",
        "phosphatase",
        "complex",
        "pool",
        "signal",
        "transcription_factor",
        "checkpoint",
        "effector",
        "gate",
        "drug_target",
        "protein",
    }
)
MOLECULAR_STATES = frozenset(
    {
        "receptor_activity",
        "gtpase_activity",
        "kinase_activity",
        "phosphatase_activity",
        "kinase_complex_activity",
        "second_messenger_pool",
        "survival_activity",
        "transcription_factor_activity",
        "complex_assembly",
        "pool_fraction",
        "damage_signal",
        "repair_flux",
        "checkpoint_activity",
        "replication_stress",
        "transcript_level",
        "apoptotic_gate",
        "permeabilization",
        "caspase_activity",
        "execution_activity",
        "poison_complex_occupancy",
        "protein_availability",
    }
)
READOUT_ROLES = frozenset({"proliferation", "survival", "arrest", "death"})

#: Cell-line input features declared by a module structure.
FEATURE_KINDS = frozenset({"hotspot", "expression", "functional_state"})
CELL_INPUT_ROLES = frozenset(
    {"modifier", "functional_state", "available_pool", "stratum", "gate"}
)
NODE_INPUT_ROLES = frozenset(
    {"activation", "inhibition", "production", "removal", "assembly", "recruitment"}
)

#: Roles that contribute a positive / negative drive to an update rule.
POSITIVE_INPUT_ROLES = frozenset(
    {
        "activation",
        "production",
        "assembly",
        "recruitment",
        "modifier",
        "functional_state",
        "available_pool",
        "stratum",
        "gate",
    }
)
NEGATIVE_INPUT_ROLES = frozenset({"inhibition", "removal"})

#: Edge mechanism classes (shared with the Stage N-1 effect vocabulary).
EDGE_MECHANISMS = frozenset(
    {
        "activation",
        "inhibition",
        "production",
        "removal",
        "assembly",
        "recruitment",
        "transcriptional_induction",
    }
)
EDGE_MECHANISM_SIGNS: Mapping[str, int] = MappingProxyType(
    {
        "activation": 1,
        "production": 1,
        "assembly": 1,
        "recruitment": 1,
        "transcriptional_induction": 1,
        "inhibition": -1,
        "removal": -1,
    }
)
#: A node input must be the registered consumer of exactly one edge whose
#: mechanism class is listed here.
MECHANISM_INPUT_ROLES: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "activation": frozenset({"activation"}),
        "inhibition": frozenset({"inhibition"}),
        "production": frozenset({"production"}),
        "removal": frozenset({"removal"}),
        "assembly": frozenset({"assembly"}),
        "recruitment": frozenset({"activation", "recruitment"}),
        "transcriptional_induction": frozenset({"production"}),
    }
)

#: Cellular contexts an edge can be restricted to.  ``generic`` means the edge
#: is part of the frozen structure independent of genotype; gated contexts are
#: declared by :class:`ContextGate`.
CONTEXTS = frozenset(
    {
        "generic",
        "beta_branch_evidence_gated",
        "tissue_context_required",
    }
)

#: Edge transfer rule: the declared contribution is ``sign * weight * source``.
EDGE_TRANSFER_RULE = "signed_stoichiometric_contribution"

EVIDENCE_KINDS = frozenset(
    {"reactome_entry", "literature_reference", "structural_declaration"}
)
RESOLUTION_STATUSES = frozenset({"design_pointer", "resolved"})
UNRESOLVED_RELEASE = "unresolved_design_pointer"

FEEDBACK_METHODS = frozenset({"bounded_contraction_fixed_point"})
FEEDBACK_BOUNDARY_CASES = (
    "bounded_iteration_convergence_required",
    "no_solution_returns_refusal",
    "multiple_solutions_returns_refusal",
    "residual_and_iteration_count_reported",
)

CROSSTALK_COMPARISONS = frozenset(
    {"preregistered_train_only_on_off_with_module_isolation"}
)


# ---------------------------------------------------------------------------
# Strict-schema helpers

_IDENTIFIER = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,63}$")
_NODE_ID = re.compile(r"^[A-Z][A-Z0-9_]*$")
_LOWER_ID = re.compile(r"^[a-z][a-z0-9_]*$")
_MOLECULE = re.compile(r"^[A-Z][A-Z0-9_-]*$")
_GENE = re.compile(r"^[A-Z][A-Z0-9-]{0,15}$")
_PARAMETER_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_READOUT_ID = re.compile(r"^[a-z][a-z0-9_]*$")
_PMID = re.compile(r"^PMID:[1-9][0-9]{6,8}$")
_DOI = re.compile(r"^DOI:10\.[0-9]{4,9}/\S+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

_FAIL = partial(contract_fail, stage="schema", object_ref=("stage_o_graph",))


def _pointer(path: str) -> str:
    text = str(path)
    if not text:
        return "/"
    return text if text.startswith("/") else "/" + text


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    _FAIL(code, _pointer(path), expected, actual, remedy=remedy)


def _text(
    value: Any,
    path: str,
    *,
    pattern: re.Pattern[str] | None = None,
    expected: str = "a non-empty string",
) -> str:
    if not isinstance(value, str) or not value:
        _wrong("E-SCHEMA-001", path, expected, value)
    if pattern is not None and not pattern.fullmatch(value):
        _wrong("E-SCHEMA-001", path, expected, value)
    return value


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _wrong("E-SCHEMA-001", path, "a boolean", type(value).__name__)
    return value


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _wrong("E-NUM-001", path, "a finite real number", value)
    number = float(value)
    if not math.isfinite(number):
        _wrong("E-NUM-001", path, "a finite real number", value)
    return number


def _unit_interval(value: Any, path: str) -> float:
    number = _number(value, path)
    if number < 0.0 or number > 1.0:
        _wrong("E-NUM-001", path, "a bounded activity in [0, 1]", value)
    return number


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _wrong("E-SCHEMA-001", path, "an integer", value)
    if value < minimum:
        _wrong("E-SCHEMA-001", path, f"an integer >= {minimum}", value)
    return value


def _sequence_of_text(
    values: Any, path: str, *, minimum: int = 0, pattern: re.Pattern[str] | None = None
) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        _wrong("E-SCHEMA-001", path, "a tuple of strings", type(values).__name__)
    if len(values) < minimum:
        _wrong("E-SCHEMA-001", path, f"at least {minimum} entries", values)
    for item in values:
        _text(item, path, pattern=pattern)
    if len(set(values)) != len(values):
        _wrong("E-MAP-001", path, "unique entries", values)
    return values


# ---------------------------------------------------------------------------
# Node inputs and cell-line input requirements


@dataclass(frozen=True)
class NodeInput:
    """One declared node dependency: an upstream node or a cell-line input.

    ``role`` fixes the sign and the edge-consumption contract: a node input of
    role ``inhibition`` must be fed by an ``inhibition`` edge with sign -1, and
    so on.  Cell inputs are resolution targets owned by the registry input
    mapping, never fitted values.
    """

    kind: str
    ref: str
    role: str

    def __post_init__(self) -> None:
        if self.kind not in {"node", "cell"}:
            _wrong("E-SCHEMA-001", "input/kind", "'node' or 'cell'", self.kind)
        if self.kind == "node":
            _text(self.ref, "input/ref", pattern=_NODE_ID)
            if self.role not in NODE_INPUT_ROLES:
                _wrong("E-SCHEMA-001", "input/role", sorted(NODE_INPUT_ROLES), self.role)
        else:
            _text(self.ref, "input/ref", pattern=_LOWER_ID)
            if self.role not in CELL_INPUT_ROLES:
                _wrong("E-SCHEMA-001", "input/role", sorted(CELL_INPUT_ROLES), self.role)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "ref": self.ref, "role": self.role}


@dataclass(frozen=True)
class CellInputRequirement:
    """A molecular-state input a module needs from the cell-line profile table.

    ``gating`` inputs (RB1/PTEN/TP53 functional state and similar) cannot be
    imputed: a missing value refuses the prediction.  Non-gating expression /
    hotspot proxies may be imputed from a frozen training reference, with the
    imputation recorded by the completeness gate.
    """

    input_id: str
    gene: str
    feature_kind: str
    gating: bool
    description: str

    def __post_init__(self) -> None:
        _text(self.input_id, "cell_input/input_id", pattern=_LOWER_ID)
        _text(self.gene, "cell_input/gene", pattern=_GENE)
        if self.feature_kind not in FEATURE_KINDS:
            _wrong("E-SCHEMA-001", "cell_input/feature_kind", sorted(FEATURE_KINDS), self.feature_kind)
        _boolean(self.gating, "cell_input/gating")
        _text(self.description, "cell_input/description")

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_id": self.input_id,
            "gene": self.gene,
            "feature_kind": self.feature_kind,
            "gating": self.gating,
            "description": self.description,
        }


# ---------------------------------------------------------------------------
# Evidence registry


@dataclass(frozen=True)
class EvidenceRecord:
    """One declared evidence location for an edge, gate or module declaration.

    ``resolution="design_pointer"`` means the citation is the design's pathway
    entry pointer only; O-2 does not claim it was resolved against a real
    Stage L snapshot.  A resolved record must name a real release and locator,
    and only a verified record may be marked resolved.
    """

    evidence_id: str
    kind: str
    stable_id: str
    release: str
    display_name: str
    locator: str
    summary: str
    resolution: str = "design_pointer"
    taxon: int | None = None
    verified: bool = False

    def __post_init__(self) -> None:
        _text(self.evidence_id, "evidence/evidence_id", pattern=_LOWER_ID)
        if self.kind not in EVIDENCE_KINDS:
            _wrong("E-SCHEMA-001", "evidence/kind", sorted(EVIDENCE_KINDS), self.kind)
        _text(self.stable_id, "evidence/stable_id")
        _text(self.release, "evidence/release")
        _text(self.display_name, "evidence/display_name")
        _text(self.locator, "evidence/locator")
        _text(self.summary, "evidence/summary")
        if self.resolution not in RESOLUTION_STATUSES:
            _wrong("E-SCHEMA-001", "evidence/resolution", sorted(RESOLUTION_STATUSES), self.resolution)
        _boolean(self.verified, "evidence/verified")
        if self.kind == "reactome_entry":
            if not self.stable_id.startswith("R-HSA-"):
                _wrong("E-SCHEMA-001", "evidence/stable_id", "a human Reactome R-HSA-... stable id", self.stable_id)
            if self.taxon != 9606:
                _wrong(
                    "E-SCHEMA-001",
                    "evidence/taxon",
                    "taxon 9606 (human) for a Reactome entry",
                    self.taxon,
                )
            if not re.fullmatch(r"R-HSA-[0-9]{3,8}", self.stable_id):
                _wrong("E-SCHEMA-001", "evidence/stable_id", "R-HSA-<digits>", self.stable_id)
        if self.kind == "literature_reference" and not (
            _PMID.fullmatch(self.stable_id) or _DOI.fullmatch(self.stable_id)
        ):
            _wrong(
                "E-SCHEMA-001",
                "evidence/stable_id",
                "a PMID:... or DOI:10.... identifier",
                self.stable_id,
            )
        if self.resolution == "design_pointer":
            if self.release != UNRESOLVED_RELEASE:
                _wrong(
                    "E-EVIDENCE-001",
                    "evidence/release",
                    UNRESOLVED_RELEASE,
                    self.release,
                    remedy="A design pointer must not claim a resolved catalog release.",
                )
            if self.verified:
                _wrong(
                    "E-EVIDENCE-001",
                    "evidence/verified",
                    False,
                    True,
                    remedy="A design pointer is declared evidence but is not verified.",
                )
        else:  # resolved
            if self.release == UNRESOLVED_RELEASE:
                _wrong(
                    "E-EVIDENCE-001",
                    "evidence/release",
                    "a concrete Stage L snapshot release",
                    self.release,
                )
            if not self.verified:
                _wrong(
                    "E-EVIDENCE-001",
                    "evidence/verified",
                    True,
                    self.verified,
                    remedy="A resolved evidence record must be verified.",
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "kind": self.kind,
            "stable_id": self.stable_id,
            "release": self.release,
            "display_name": self.display_name,
            "locator": self.locator,
            "summary": self.summary,
            "resolution": self.resolution,
            "taxon": self.taxon,
            "verified": self.verified,
        }


# ---------------------------------------------------------------------------
# Update-rule vocabulary (closed, computable, with explicit boundary cases)


@dataclass(frozen=True)
class UpdateRule:
    """One declared node state equation."""

    rule_id: str
    formula: str
    accepted_roles: frozenset[str]
    positive_roles: frozenset[str]
    negative_roles: frozenset[str]
    min_positive: int
    min_negative: int
    exact_inputs: int | None
    output_unit: str
    bounds: tuple[float, float]
    boundary_cases: tuple[str, ...]
    bias: float = 0.0

    def __post_init__(self) -> None:
        _text(self.rule_id, "update_rule/rule_id", pattern=_LOWER_ID)
        _text(self.formula, "update_rule/formula")
        if not self.accepted_roles:
            _wrong("E-SCHEMA-001", "update_rule/accepted_roles", "a non-empty role set", self.accepted_roles)
        if not self.accepted_roles >= (self.positive_roles | self.negative_roles):
            _wrong(
                "E-SCHEMA-001",
                "update_rule/positive_roles",
                "accepted roles to include all signed roles",
                sorted(self.accepted_roles),
            )
        if self.output_unit not in {"as_declared", *NODE_UNITS}:
            _wrong("E-SCHEMA-001", "update_rule/output_unit", sorted({"as_declared", *NODE_UNITS}), self.output_unit)
        _integer(self.min_positive, "update_rule/min_positive")
        _integer(self.min_negative, "update_rule/min_negative")
        if not isinstance(self.bounds, tuple) or len(self.bounds) != 2:
            _wrong("E-SCHEMA-001", "update_rule/bounds", "(lower, upper)", self.bounds)
        lower, upper = self.bounds
        lower = _number(lower, "update_rule/bounds/lower")
        upper = _number(upper, "update_rule/bounds/upper")
        if not lower < upper:
            _wrong("E-SCHEMA-001", "update_rule/bounds", "lower < upper", (lower, upper))
        if self.exact_inputs is not None:
            _integer(self.exact_inputs, "update_rule/exact_inputs")
        if not self.boundary_cases:
            _wrong("E-SCHEMA-001", "update_rule/boundary_cases", "a non-empty tuple", self.boundary_cases)
        object.__setattr__(self, "bounds", (lower, upper))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "formula": self.formula,
            "accepted_roles": sorted(self.accepted_roles),
            "positive_roles": sorted(self.positive_roles),
            "negative_roles": sorted(self.negative_roles),
            "min_positive": self.min_positive,
            "min_negative": self.min_negative,
            "exact_inputs": self.exact_inputs,
            "output_unit": self.output_unit,
            "bounds": list(self.bounds),
            "boundary_cases": list(self.boundary_cases),
            "bias": self.bias,
        }


_POS = frozenset({"activation", "production", "assembly", "recruitment"})
_NEG = frozenset({"inhibition", "removal"})
_CELL_POS = frozenset(
    {"modifier", "functional_state", "available_pool", "stratum", "gate"}
)

UPDATE_RULES: tuple[UpdateRule, ...] = (
    UpdateRule(
        rule_id="direct_state",
        formula="x = clip(u, 0, 1) for the single declared input u",
        accepted_roles=_POS | _NEG | _CELL_POS,
        positive_roles=_POS | _CELL_POS,
        negative_roles=_NEG,
        min_positive=1,
        min_negative=0,
        exact_inputs=1,
        output_unit="as_declared",
        bounds=(0.0, 1.0),
        boundary_cases=("single_input_clipped_to_unit_interval",),
    ),
    UpdateRule(
        rule_id="opposing_drive",
        formula="x = clip(sum(positive drives) - sum(negative drives), 0, 1)",
        accepted_roles=_POS | _NEG | _CELL_POS,
        positive_roles=_POS | _CELL_POS,
        negative_roles=_NEG,
        min_positive=1,
        min_negative=0,
        exact_inputs=None,
        output_unit="dimensionless",
        bounds=(0.0, 1.0),
        boundary_cases=("clipped_at_zero_and_one",),
    ),
    UpdateRule(
        rule_id="bounded_signed_sum",
        formula="x = clip(reference_bias + sum(positive drives) - sum(negative drives), 0, 1)",
        accepted_roles=_POS | _NEG | _CELL_POS,
        positive_roles=_POS | _CELL_POS,
        negative_roles=_NEG,
        min_positive=0,
        min_negative=0,
        exact_inputs=None,
        output_unit="dimensionless",
        bounds=(0.0, 1.0),
        boundary_cases=("clipped_at_zero_and_one", "no_drive_returns_reference_bias"),
        bias=0.5,
    ),
    UpdateRule(
        rule_id="linear_transcription",
        formula="x = clip(sum(positive transcriptional drives), 0, 1)",
        accepted_roles=frozenset({"activation", "production", "modifier"}),
        positive_roles=frozenset({"activation", "production", "modifier"}),
        negative_roles=frozenset(),
        min_positive=1,
        min_negative=0,
        exact_inputs=None,
        output_unit="dimensionless",
        bounds=(0.0, 1.0),
        boundary_cases=("zero_drive_returns_zero",),
    ),
    UpdateRule(
        rule_id="bounded_product",
        formula="x = clip(product(positive drives) * product(1 - negative drives), 0, 1)",
        accepted_roles=_POS | _NEG | _CELL_POS,
        positive_roles=_POS | _CELL_POS,
        negative_roles=_NEG,
        min_positive=2,
        min_negative=0,
        exact_inputs=None,
        output_unit="dimensionless",
        bounds=(0.0, 1.0),
        boundary_cases=(
            "any_zero_positive_factor_returns_zero",
            "any_unit_negative_factor_returns_zero",
        ),
    ),
    UpdateRule(
        rule_id="production_removal_ratio",
        formula="x = s / (s + r) with s = sum(production drives) and r = sum(removal drives)",
        accepted_roles=frozenset({"production", "removal"}),
        positive_roles=frozenset({"production"}),
        negative_roles=frozenset({"removal"}),
        min_positive=1,
        min_negative=1,
        exact_inputs=None,
        output_unit="fraction_of_pool",
        bounds=(0.0, 1.0),
        boundary_cases=(
            "s_plus_r_equals_zero_returns_zero",
            "total_pool_normalised_to_one",
        ),
    ),
    UpdateRule(
        rule_id="release_from_inhibition",
        formula="x = clip(1 - sum(inhibitory drives), 0, 1)",
        accepted_roles=frozenset({"inhibition"}),
        positive_roles=frozenset(),
        negative_roles=frozenset({"inhibition"}),
        min_positive=0,
        min_negative=1,
        exact_inputs=None,
        output_unit="dimensionless",
        bounds=(0.0, 1.0),
        boundary_cases=("inhibition_at_or_above_one_returns_zero",),
    ),
    UpdateRule(
        rule_id="pool_partition",
        formula=(
            "x = available_pool * (1 - clip(sum(phosphorylation drives), 0, 1)); "
            "RB_active + RB_phosphorylated = RB_available"
        ),
        accepted_roles=frozenset({"available_pool", "inhibition"}),
        positive_roles=frozenset({"available_pool"}),
        negative_roles=frozenset({"inhibition"}),
        min_positive=1,
        min_negative=1,
        exact_inputs=None,
        output_unit="fraction_of_pool",
        bounds=(0.0, 1.0),
        boundary_cases=(
            "available_pool_zero_returns_zero_regardless_of_phosphorylation",
            "zero_phosphorylation_returns_available_pool",
        ),
    ),
    UpdateRule(
        rule_id="gated_sum",
        formula=(
            "x = clip(sum(positive drives) - sum(negative drives), 0, 1) "
            "* product(gate states)"
        ),
        accepted_roles=frozenset({"activation", "production", "inhibition", "gate"}),
        positive_roles=frozenset({"activation", "production"}),
        negative_roles=frozenset({"inhibition"}),
        min_positive=1,
        min_negative=0,
        exact_inputs=None,
        output_unit="dimensionless",
        bounds=(0.0, 1.0),
        boundary_cases=(
            "zero_gate_returns_zero_even_with_drive",
            "clipped_at_zero_and_one",
        ),
    ),
    UpdateRule(
        rule_id="threshold_gate",
        formula="x = 1 if clip(sum(positive drives), 0, 1) > threshold else 0",
        accepted_roles=frozenset({"activation", "modifier"}),
        positive_roles=frozenset({"activation", "modifier"}),
        negative_roles=frozenset(),
        min_positive=1,
        min_negative=0,
        exact_inputs=None,
        output_unit="dimensionless",
        bounds=(0.0, 1.0),
        boundary_cases=(
            "drive_equal_to_threshold_returns_zero",
            "threshold_fixed_by_declared_scale_convention",
        ),
    ),
)

UPDATE_RULE_MAP: Mapping[str, UpdateRule] = MappingProxyType(
    {rule.rule_id: rule for rule in UPDATE_RULES}
)


def _clip(value: float, bounds: tuple[float, float]) -> float:
    return min(max(value, bounds[0]), bounds[1])


def evaluate_update_rule(
    rule_id: str,
    inputs: Sequence[tuple[str, float]],
    *,
    threshold: float | None = None,
) -> float:
    """Evaluate one declared update rule on bounded role-tagged inputs.

    ``inputs`` entries are ``(role, value)`` pairs.  Values are bounded
    activities in ``[0, 1]``; unknown roles, missing required drives and
    non-finite values are rejected.  The result is clipped to the declared
    rule bounds and validated finite.
    """

    rule = UPDATE_RULE_MAP.get(rule_id)
    if rule is None:
        _wrong(
            "E-MAP-001",
            f"update_rule/{rule_id}",
            "a declared update rule",
            rule_id,
            remedy="Unknown state equations are rejected, never defaulted.",
        )
    if not isinstance(inputs, tuple) and not isinstance(inputs, list):
        _wrong("E-SCHEMA-001", "update_rule/inputs", "a sequence of (role, value)", type(inputs).__name__)
    pairs: list[tuple[str, float]] = []
    for entry in inputs:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            _wrong("E-SCHEMA-001", "update_rule/inputs", "(role, value) pairs", entry)
        role, value = entry
        if role not in rule.accepted_roles:
            _wrong(
                "E-MAP-001",
                f"update_rule/{rule_id}/{role}",
                sorted(rule.accepted_roles),
                role,
                remedy="A node input role must be accepted by its declared update rule.",
            )
        pairs.append((role, _unit_interval(value, f"update_rule/{rule_id}/{role}")))
    if rule.exact_inputs is not None and len(pairs) != rule.exact_inputs:
        _wrong(
            "E-MAP-001",
            f"update_rule/{rule_id}/inputs",
            f"exactly {rule.exact_inputs} declared inputs",
            len(pairs),
        )
    positives = [value for role, value in pairs if role in rule.positive_roles]
    negatives = [value for role, value in pairs if role in rule.negative_roles]
    if len(positives) < rule.min_positive:
        _wrong(
            "E-MAP-001",
            f"update_rule/{rule_id}/positive",
            f"at least {rule.min_positive} positive input(s)",
            len(positives),
        )
    if len(negatives) < rule.min_negative:
        _wrong(
            "E-MAP-001",
            f"update_rule/{rule_id}/negative",
            f"at least {rule.min_negative} negative input(s)",
            len(negatives),
        )
    if rule_id == "direct_state":
        result = pairs[0][1]
    elif rule_id in {"opposing_drive", "linear_transcription"}:
        result = math.fsum(positives) - math.fsum(negatives)
    elif rule_id == "bounded_signed_sum":
        result = rule.bias + math.fsum(positives) - math.fsum(negatives)
    elif rule_id == "bounded_product":
        product = 1.0
        for value in positives:
            product *= value
        for value in negatives:
            product *= 1.0 - value
        result = product
    elif rule_id == "production_removal_ratio":
        production = math.fsum(value for role, value in pairs if role == "production")
        removal = math.fsum(value for role, value in pairs if role == "removal")
        total = production + removal
        result = 0.0 if total == 0.0 else production / total
    elif rule_id == "release_from_inhibition":
        result = 1.0 - math.fsum(negatives)
    elif rule_id == "pool_partition":
        available = math.fsum(value for role, value in pairs if role == "available_pool")
        phosphorylation = min(math.fsum(negatives), 1.0)
        result = available * (1.0 - phosphorylation)
    elif rule_id == "gated_sum":
        gate = 1.0
        for role, value in pairs:
            if role == "gate":
                gate *= value
        result = _clip(math.fsum(positives) - math.fsum(negatives), rule.bounds) * gate
    elif rule_id == "threshold_gate":
        cutoff = rule.bias if threshold is None else _unit_interval(threshold, "update_rule/threshold")
        drive = _clip(math.fsum(positives), rule.bounds)
        result = 1.0 if drive > cutoff else 0.0
    else:  # pragma: no cover - closed vocabulary above
        raise AssertionError(f"undeclared update rule {rule_id!r}")
    result = _number(result, f"update_rule/{rule_id}/result")
    bounded = _clip(result, rule.bounds)
    if result < rule.bounds[0] - 1e-12 or result > rule.bounds[1] + 1e-12:
        _wrong(
            "E-NUM-001",
            f"update_rule/{rule_id}/result",
            f"a value within {rule.bounds}",
            result,
        )
    return bounded


# ---------------------------------------------------------------------------
# Node, edge, readout, gate, feedback and module declarations


@dataclass(frozen=True)
class NodeSpec:
    """One frozen molecular node."""

    node_id: str
    label: str
    role: str
    molecular_state: str
    compartment: str
    unit: str
    inputs: tuple[NodeInput, ...]
    update_rule: str
    merged_members: tuple[str, ...]
    description: str
    scale_parameter: str
    merge_rationale: str = ""
    lost_information: str = ""
    threshold_parameter: str | None = None
    gate_id: str | None = None
    drug_target_eligible: bool = False

    def __post_init__(self) -> None:
        _text(self.node_id, "node/node_id", pattern=_NODE_ID)
        _text(self.label, "node/label")
        if self.role not in NODE_ROLES:
            _wrong("E-SCHEMA-001", f"{self.node_id}/role", sorted(NODE_ROLES), self.role)
        if self.molecular_state not in MOLECULAR_STATES:
            _wrong(
                "E-SCHEMA-001",
                f"{self.node_id}/molecular_state",
                sorted(MOLECULAR_STATES),
                self.molecular_state,
            )
        if self.compartment not in COMPARTMENTS:
            _wrong("E-SCHEMA-001", f"{self.node_id}/compartment", sorted(COMPARTMENTS), self.compartment)
        if self.unit not in NODE_UNITS:
            _wrong("E-UNIT-001", f"{self.node_id}/unit", sorted(NODE_UNITS), self.unit)
        if not isinstance(self.inputs, tuple) or not self.inputs:
            _wrong("E-SCHEMA-001", f"{self.node_id}/inputs", "a non-empty tuple of node inputs", self.inputs)
        for item in self.inputs:
            if not isinstance(item, NodeInput):
                _wrong("E-SCHEMA-001", f"{self.node_id}/inputs", "NodeInput instances", type(item).__name__)
        refs = [(item.kind, item.ref) for item in self.inputs]
        if len(set(refs)) != len(refs):
            _wrong("E-MAP-001", f"{self.node_id}/inputs", "unique (kind, ref) inputs", refs)
        rule = UPDATE_RULE_MAP.get(self.update_rule)
        if rule is None:
            _wrong(
                "E-MAP-001",
                f"{self.node_id}/update_rule",
                "a declared update rule",
                self.update_rule,
            )
        for item in self.inputs:
            if item.role not in rule.accepted_roles:
                _wrong(
                    "E-MAP-001",
                    f"{self.node_id}/{item.ref}/role",
                    sorted(rule.accepted_roles),
                    item.role,
                    remedy="The declared update rule does not accept this input role.",
                )
        positive = sum(item.role in rule.positive_roles for item in self.inputs)
        negative = sum(item.role in rule.negative_roles for item in self.inputs)
        if positive < rule.min_positive:
            _wrong(
                "E-MAP-001",
                f"{self.node_id}/update_rule",
                f"at least {rule.min_positive} positive input(s) for {self.update_rule}",
                positive,
            )
        if negative < rule.min_negative:
            _wrong(
                "E-MAP-001",
                f"{self.node_id}/update_rule",
                f"at least {rule.min_negative} negative input(s) for {self.update_rule}",
                negative,
            )
        if rule.exact_inputs is not None and len(self.inputs) != rule.exact_inputs:
            _wrong(
                "E-MAP-001",
                f"{self.node_id}/inputs",
                f"exactly {rule.exact_inputs} input(s) for {self.update_rule}",
                len(self.inputs),
            )
        if rule.output_unit != "as_declared" and self.unit != rule.output_unit:
            _wrong(
                "E-UNIT-001",
                f"{self.node_id}/unit",
                rule.output_unit,
                self.unit,
                remedy=f"Update rule {self.update_rule!r} fixes the declared unit.",
            )
        if not isinstance(self.merged_members, tuple):
            _wrong("E-SCHEMA-001", f"{self.node_id}/merged_members", "a tuple", type(self.merged_members).__name__)
        for member in self.merged_members:
            _text(member, f"{self.node_id}/merged_members", pattern=_MOLECULE)
        if len(set(self.merged_members)) != len(self.merged_members):
            _wrong("E-MAP-001", f"{self.node_id}/merged_members", "unique members", self.merged_members)
        if len(self.merged_members) > 1:
            _text(
                self.merge_rationale,
                f"{self.node_id}/merge_rationale",
                expected="a non-empty rationale for a merged node",
            )
            _text(
                self.lost_information,
                f"{self.node_id}/lost_information",
                expected="a non-empty lost-information record for a merged node",
            )
        elif self.merge_rationale or self.lost_information:
            _wrong(
                "E-SCHEMA-001",
                f"{self.node_id}/merge_rationale",
                "an empty rationale for a non-merged node",
                self.merge_rationale,
            )
        _text(self.description, f"{self.node_id}/description")
        _text(self.scale_parameter, f"{self.node_id}/scale_parameter", pattern=_PARAMETER_NAME)
        if self.threshold_parameter is not None:
            _text(self.threshold_parameter, f"{self.node_id}/threshold_parameter", pattern=_PARAMETER_NAME)
        if self.update_rule == "threshold_gate" and self.threshold_parameter is None:
            _wrong(
                "E-EVIDENCE-001",
                f"{self.node_id}/threshold_parameter",
                "a declared threshold parameter for threshold_gate",
                None,
                remedy="A threshold gate must reference its declared fixed threshold.",
            )
        if self.update_rule != "threshold_gate" and self.threshold_parameter is not None:
            _wrong(
                "E-SCHEMA-001",
                f"{self.node_id}/threshold_parameter",
                "None for a non-threshold rule",
                self.threshold_parameter,
            )
        if self.gate_id is not None:
            _text(self.gate_id, f"{self.node_id}/gate_id", pattern=_LOWER_ID)
        _boolean(self.drug_target_eligible, f"{self.node_id}/drug_target_eligible")
        if self.drug_target_eligible and self.gate_id is not None:
            _wrong(
                "E-EVIDENCE-001",
                f"{self.node_id}/drug_target_eligible",
                False,
                True,
                remedy="A drug target inside an evidence-gated branch is refused by the mapping gate.",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "label": self.label,
            "role": self.role,
            "molecular_state": self.molecular_state,
            "compartment": self.compartment,
            "unit": self.unit,
            "inputs": [item.to_dict() for item in self.inputs],
            "update_rule": self.update_rule,
            "merged_members": list(self.merged_members),
            "merge_rationale": self.merge_rationale,
            "lost_information": self.lost_information,
            "description": self.description,
            "scale_parameter": self.scale_parameter,
            "threshold_parameter": self.threshold_parameter,
            "gate_id": self.gate_id,
            "drug_target_eligible": self.drug_target_eligible,
        }


@dataclass(frozen=True)
class EdgeSpec:
    """One frozen directed edge with sign, mechanism, evidence and context."""

    edge_id: str
    source: str
    target: str
    sign: int
    mechanism_class: str
    mechanism: str
    evidence_id: str
    context: str
    is_feedback: bool
    weight_parameter: str
    transfer_rule: str = EDGE_TRANSFER_RULE

    def __post_init__(self) -> None:
        _text(self.edge_id, "edge/edge_id", pattern=_NODE_ID)
        _text(self.source, f"{self.edge_id}/source", pattern=_NODE_ID)
        _text(self.target, f"{self.edge_id}/target", pattern=_NODE_ID)
        if self.source == self.target:
            _wrong("E-SCHEMA-001", f"{self.edge_id}/target", "a node different from source", self.target)
        if self.mechanism_class not in EDGE_MECHANISMS:
            _wrong(
                "E-SCHEMA-001",
                f"{self.edge_id}/mechanism_class",
                sorted(EDGE_MECHANISMS),
                self.mechanism_class,
            )
        expected_sign = EDGE_MECHANISM_SIGNS[self.mechanism_class]
        if isinstance(self.sign, bool) or not isinstance(self.sign, int) or self.sign != expected_sign:
            _wrong(
                "E-EVIDENCE-001",
                f"{self.edge_id}/sign",
                expected_sign,
                self.sign,
                remedy=f"Mechanism class {self.mechanism_class!r} fixes the edge sign.",
            )
        _boolean(self.is_feedback, f"{self.edge_id}/is_feedback")
        if self.is_feedback and self.sign != -1:
            _wrong(
                "E-EVIDENCE-001",
                f"{self.edge_id}/sign",
                -1,
                self.sign,
                remedy="Only a negative feedback edge may close a loop; ERK-DUSP6 is the declared case.",
            )
        _text(self.mechanism, f"{self.edge_id}/mechanism")
        _text(self.evidence_id, f"{self.edge_id}/evidence_id", pattern=_LOWER_ID)
        if self.context not in CONTEXTS:
            _wrong("E-CONTEXT-001", f"{self.edge_id}/context", sorted(CONTEXTS), self.context)
        _text(self.weight_parameter, f"{self.edge_id}/weight_parameter", pattern=_PARAMETER_NAME)
        if self.transfer_rule != EDGE_TRANSFER_RULE:
            _wrong(
                "E-SCHEMA-001",
                f"{self.edge_id}/transfer_rule",
                EDGE_TRANSFER_RULE,
                self.transfer_rule,
            )

    @property
    def is_activation(self) -> bool:
        return self.sign > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source": self.source,
            "target": self.target,
            "sign": self.sign,
            "mechanism_class": self.mechanism_class,
            "mechanism": self.mechanism,
            "evidence_id": self.evidence_id,
            "context": self.context,
            "is_feedback": self.is_feedback,
            "weight_parameter": self.weight_parameter,
            "transfer_rule": self.transfer_rule,
        }


@dataclass(frozen=True)
class ReadoutSpec:
    """One declared decision exit of a module."""

    readout_id: str
    label: str
    role: str
    nodes: tuple[str, ...]
    amplitude_parameter: str
    description: str
    sign_convention: str
    applicable_context: str = "generic"

    def __post_init__(self) -> None:
        _text(self.readout_id, "readout/readout_id", pattern=_READOUT_ID)
        _text(self.label, "readout/label")
        if self.role not in READOUT_ROLES:
            _wrong("E-SCHEMA-001", "readout/role", sorted(READOUT_ROLES), self.role)
        _sequence_of_text(self.nodes, "readout/nodes", minimum=1, pattern=_NODE_ID)
        _text(self.amplitude_parameter, "readout/amplitude_parameter", pattern=_PARAMETER_NAME)
        _text(self.description, "readout/description")
        _text(self.sign_convention, "readout/sign_convention")
        if self.applicable_context not in CONTEXTS:
            _wrong("E-CONTEXT-001", "readout/applicable_context", sorted(CONTEXTS), self.applicable_context)

    def to_dict(self) -> dict[str, Any]:
        return {
            "readout_id": self.readout_id,
            "label": self.label,
            "role": self.role,
            "nodes": list(self.nodes),
            "amplitude_parameter": self.amplitude_parameter,
            "description": self.description,
            "sign_convention": self.sign_convention,
            "applicable_context": self.applicable_context,
        }


@dataclass(frozen=True)
class ContextGate:
    """An evidence-gated sub-branch that is frozen closed in Stage O-2.

    A gate may only declare ``default_enabled=True`` when its evidence record is
    verified.  Stage O-2 freezes every gate closed: no response column has been
    inspected, so no branch may be added on a fitting residual.
    """

    gate_id: str
    label: str
    description: str
    evidence_id: str
    required_verified_evidence: bool
    default_enabled: bool
    context: str

    def __post_init__(self) -> None:
        _text(self.gate_id, "gate/gate_id", pattern=_LOWER_ID)
        _text(self.label, "gate/label")
        _text(self.description, "gate/description")
        _text(self.evidence_id, "gate/evidence_id", pattern=_LOWER_ID)
        _boolean(self.required_verified_evidence, "gate/required_verified_evidence")
        _boolean(self.default_enabled, "gate/default_enabled")
        if self.context not in CONTEXTS:
            _wrong("E-CONTEXT-001", "gate/context", sorted(CONTEXTS), self.context)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "label": self.label,
            "description": self.description,
            "evidence_id": self.evidence_id,
            "required_verified_evidence": self.required_verified_evidence,
            "default_enabled": self.default_enabled,
            "context": self.context,
        }


@dataclass(frozen=True)
class FeedbackSolution:
    """Declared solve rule for a negative feedback loop (solver owned by O-3)."""

    solution_id: str
    cycle_nodes: tuple[str, ...]
    feedback_edges: tuple[str, ...]
    method: str
    max_iterations: int
    tolerance: float
    boundary_cases: tuple[str, ...] = FEEDBACK_BOUNDARY_CASES

    def __post_init__(self) -> None:
        _text(self.solution_id, "feedback/solution_id", pattern=_LOWER_ID)
        _sequence_of_text(self.cycle_nodes, "feedback/cycle_nodes", minimum=2, pattern=_NODE_ID)
        _sequence_of_text(self.feedback_edges, "feedback/feedback_edges", minimum=1, pattern=_NODE_ID)
        if self.method not in FEEDBACK_METHODS:
            _wrong("E-SCHEMA-001", "feedback/method", sorted(FEEDBACK_METHODS), self.method)
        _integer(self.max_iterations, "feedback/max_iterations", minimum=1)
        tolerance = _number(self.tolerance, "feedback/tolerance")
        if not tolerance > 0.0:
            _wrong("E-SCHEMA-001", "feedback/tolerance", "a positive tolerance", tolerance)
        if not self.boundary_cases:
            _wrong("E-SCHEMA-001", "feedback/boundary_cases", "a non-empty tuple", self.boundary_cases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "solution_id": self.solution_id,
            "cycle_nodes": list(self.cycle_nodes),
            "feedback_edges": list(self.feedback_edges),
            "method": self.method,
            "max_iterations": self.max_iterations,
            "tolerance": self.tolerance,
            "boundary_cases": list(self.boundary_cases),
        }


@dataclass(frozen=True)
class ModuleGraph:
    """One frozen module graph: structure, inputs, exits, gates and evidence."""

    schema: str
    module_id: str
    label: str
    version: str
    nodes: tuple[NodeSpec, ...]
    edges: tuple[EdgeSpec, ...]
    evidence: tuple[EvidenceRecord, ...]
    cell_inputs: tuple[CellInputRequirement, ...]
    readouts: tuple[ReadoutSpec, ...]
    context_gates: tuple[ContextGate, ...]
    feedback_solutions: tuple[FeedbackSolution, ...]
    scope_exclusions: tuple[str, ...]
    derived_from: str = ""

    def __post_init__(self) -> None:
        if self.schema != MODULE_GRAPH_SCHEMA:
            _wrong("E-SCHEMA-001", "module/schema", MODULE_GRAPH_SCHEMA, self.schema)
        _text(self.module_id, "module/module_id", pattern=_IDENTIFIER)
        _text(self.label, "module/label")
        _text(self.version, "module/version")
        if not isinstance(self.nodes, tuple) or not self.nodes:
            _wrong("E-SCHEMA-001", "module/nodes", "a non-empty tuple", self.nodes)
        if not isinstance(self.edges, tuple) or not self.edges:
            _wrong("E-SCHEMA-001", "module/edges", "a non-empty tuple", self.edges)
        if not isinstance(self.evidence, tuple) or not self.evidence:
            _wrong("E-SCHEMA-001", "module/evidence", "a non-empty tuple", self.evidence)
        if not isinstance(self.readouts, tuple) or not self.readouts:
            _wrong("E-SCHEMA-001", "module/readouts", "a non-empty tuple", self.readouts)
        if not isinstance(self.scope_exclusions, tuple) or not self.scope_exclusions:
            _wrong("E-SCHEMA-001", "module/scope_exclusions", "a non-empty tuple", self.scope_exclusions)
        if self.derived_from:
            _text(self.derived_from, "module/derived_from")
        for exclusion in self.scope_exclusions:
            _text(exclusion, "module/scope_exclusions")

        node_ids = [node.node_id for node in self.nodes]
        if len(set(node_ids)) != len(node_ids):
            _wrong("E-MAP-001", "module/nodes", "unique node ids", node_ids)
        node_map = {node.node_id: node for node in self.nodes}
        edge_ids = [edge.edge_id for edge in self.edges]
        if len(set(edge_ids)) != len(edge_ids):
            _wrong("E-MAP-001", "module/edges", "unique edge ids", edge_ids)
        evidence_ids = [record.evidence_id for record in self.evidence]
        if len(set(evidence_ids)) != len(evidence_ids):
            _wrong("E-MAP-001", "module/evidence", "unique evidence ids", evidence_ids)
        evidence_map = {record.evidence_id: record for record in self.evidence}
        gate_ids = [gate.gate_id for gate in self.context_gates]
        if len(set(gate_ids)) != len(gate_ids):
            _wrong("E-MAP-001", "module/context_gates", "unique gate ids", gate_ids)
        gate_map = {gate.gate_id: gate for gate in self.context_gates}
        cell_input_ids = [item.input_id for item in self.cell_inputs]
        if len(set(cell_input_ids)) != len(cell_input_ids):
            _wrong("E-MAP-001", "module/cell_inputs", "unique cell input ids", cell_input_ids)
        cell_input_map = {item.input_id: item for item in self.cell_inputs}
        readout_ids = [item.readout_id for item in self.readouts]
        if len(set(readout_ids)) != len(readout_ids):
            _wrong("E-MAP-001", "module/readouts", "unique readout ids", readout_ids)
        readout_nodes = {node for item in self.readouts for node in item.nodes}
        for readout in self.readouts:
            for node_id in readout.nodes:
                if node_id not in node_map:
                    _wrong("E-MAP-001", f"readout/{readout.readout_id}/nodes", "a declared node", node_id)
        for node in self.nodes:
            for item in node.inputs:
                if item.kind == "node" and item.ref not in node_map:
                    _wrong(
                        "E-MAP-001",
                        f"{node.node_id}/inputs",
                        "a declared upstream node",
                        item.ref,
                        remedy="Dependencies on undeclared nodes are rejected, not defaulted.",
                    )
                if item.kind == "cell" and item.ref not in cell_input_map:
                    _wrong(
                        "E-MAP-001",
                        f"{node.node_id}/inputs",
                        "a declared cell-line input requirement",
                        item.ref,
                    )
            if node.gate_id is not None and node.gate_id not in gate_map:
                _wrong("E-MAP-001", f"{node.node_id}/gate_id", "a declared context gate", node.gate_id)
        for gate in self.context_gates:
            if gate.evidence_id not in evidence_map:
                _wrong("E-REF-001", f"gate/{gate.gate_id}/evidence_id", "a declared evidence record", gate.evidence_id)
            affected = [node.node_id for node in self.nodes if node.gate_id == gate.gate_id]
            if not affected:
                _wrong("E-MAP-001", f"gate/{gate.gate_id}", "at least one gated node", 0)
            if gate.default_enabled and not evidence_map[gate.evidence_id].verified:
                _wrong(
                    "E-EVIDENCE-001",
                    f"gate/{gate.gate_id}/default_enabled",
                    False,
                    True,
                    remedy="An evidence-gated branch opens only after its evidence is verified; O-2 freezes gates closed.",
                )

        consumed: dict[tuple[str, str, str], str] = {}
        pairs: list[tuple[str, str]] = []
        for edge in self.edges:
            if not isinstance(edge, EdgeSpec):
                _wrong("E-SCHEMA-001", "module/edges", "EdgeSpec instances", type(edge).__name__)
            if edge.source not in node_map:
                _wrong("E-MAP-001", f"{edge.edge_id}/source", "a declared node", edge.source)
            if edge.target not in node_map:
                _wrong("E-MAP-001", f"{edge.edge_id}/target", "a declared node", edge.target)
            if edge.evidence_id not in evidence_map:
                _wrong(
                    "E-REF-001",
                    f"{edge.edge_id}/evidence_id",
                    "a declared evidence record",
                    edge.evidence_id,
                    remedy="Unknown evidence is rejected instead of silently accepted.",
                )
            source = node_map[edge.source]
            target = node_map[edge.target]
            if edge.mechanism_class != "transcriptional_induction":
                allowed = COMPARTMENT_FLOW[source.compartment]
                if target.compartment not in allowed:
                    _wrong(
                        "E-SPACE-001",
                        f"{edge.edge_id}/target",
                        f"a compartment reachable from {source.compartment}",
                        target.compartment,
                    )
            pairs.append((edge.source, edge.target))
            allowed_roles = MECHANISM_INPUT_ROLES[edge.mechanism_class]
            matching = [
                item
                for item in target.inputs
                if item.kind == "node" and item.ref == edge.source and item.role in allowed_roles
            ]
            if len(matching) != 1:
                _wrong(
                    "E-MAP-001",
                    f"{edge.edge_id}/target",
                    f"exactly one {sorted(allowed_roles)} input on {edge.target}",
                    [item.role for item in target.inputs],
                    remedy="Every edge must be consumed by exactly one declared node input.",
                )
            key = (edge.target, edge.source, matching[0].role)
            if key in consumed:
                _wrong("E-MAP-001", f"{edge.edge_id}", "a unique consumed node input", consumed[key])
            consumed[key] = edge.edge_id
        if len(set(pairs)) != len(pairs):
            _wrong("E-MAP-001", "module/edges", "unique directed node pairs", pairs)
        for node in self.nodes:
            for item in node.inputs:
                if item.kind != "node":
                    continue
                key = (node.node_id, item.ref, item.role)
                if key not in consumed:
                    _wrong(
                        "E-MAP-001",
                        f"{node.node_id}/inputs",
                        "an incoming edge consuming this node input",
                        item.ref,
                        remedy="Undeclared dependencies are rejected; every input needs an evidence-backed edge.",
                    )
        for cell_input in self.cell_inputs:
            used = [
                node.node_id
                for node in self.nodes
                if any(item.kind == "cell" and item.ref == cell_input.input_id for item in node.inputs)
            ]
            if not used:
                _wrong(
                    "E-MAP-001",
                    f"cell_input/{cell_input.input_id}",
                    "at least one consuming node",
                    0,
                )

        feedback_edges = [edge for edge in self.edges if edge.is_feedback]
        for solution in self.feedback_solutions:
            if not isinstance(solution, FeedbackSolution):
                _wrong("E-SCHEMA-001", "module/feedback_solutions", "FeedbackSolution instances", type(solution).__name__)
            for node_id in solution.cycle_nodes:
                if node_id not in node_map:
                    _wrong("E-MAP-001", f"feedback/{solution.solution_id}", "declared cycle nodes", node_id)
            for edge_id in solution.feedback_edges:
                if edge_id not in edge_ids:
                    _wrong("E-MAP-001", f"feedback/{solution.solution_id}", "declared feedback edges", edge_id)
        solved_edges = {edge_id for solution in self.feedback_solutions for edge_id in solution.feedback_edges}
        for edge in feedback_edges:
            if edge.edge_id not in solved_edges:
                _wrong(
                    "E-EVIDENCE-001",
                    f"{edge.edge_id}/is_feedback",
                    "a declared bounded fixed-point solve rule",
                    None,
                    remedy="A feedback loop without a declared solver cannot pass the completeness gate.",
                )
        if not feedback_edges and self.feedback_solutions:
            _wrong(
                "E-SCHEMA-001",
                "module/feedback_solutions",
                "no feedback solution without a feedback edge",
                len(self.feedback_solutions),
            )
        for node_id in readout_nodes:
            if node_map[node_id].gate_id is not None:
                _wrong(
                    "E-EVIDENCE-001",
                    f"readout/{node_id}",
                    "an ungated readout node",
                    node_map[node_id].gate_id,
                )

    # -- identity and registries -------------------------------------------------

    @property
    def node_ids(self) -> tuple[str, ...]:
        return tuple(node.node_id for node in self.nodes)

    @property
    def edge_ids(self) -> tuple[str, ...]:
        return tuple(edge.edge_id for edge in self.edges)

    @property
    def node_map(self) -> Mapping[str, NodeSpec]:
        return MappingProxyType({node.node_id: node for node in self.nodes})

    @property
    def edge_map(self) -> Mapping[str, EdgeSpec]:
        return MappingProxyType({edge.edge_id: edge for edge in self.edges})

    @property
    def evidence_map(self) -> Mapping[str, EvidenceRecord]:
        return MappingProxyType({record.evidence_id: record for record in self.evidence})

    @property
    def cell_input_map(self) -> Mapping[str, CellInputRequirement]:
        return MappingProxyType({item.input_id: item for item in self.cell_inputs})

    @property
    def readout_map(self) -> Mapping[str, ReadoutSpec]:
        return MappingProxyType({item.readout_id: item for item in self.readouts})

    @property
    def gate_map(self) -> Mapping[str, ContextGate]:
        return MappingProxyType({gate.gate_id: gate for gate in self.context_gates})

    @property
    def readout_node_ids(self) -> tuple[str, ...]:
        return tuple(node for readout in self.readouts for node in readout.nodes)

    @property
    def source_node_ids(self) -> tuple[str, ...]:
        incoming = {edge.target for edge in self.edges}
        return tuple(node_id for node_id in self.node_ids if node_id not in incoming)

    @property
    def drug_target_node_ids(self) -> tuple[str, ...]:
        return tuple(node.node_id for node in self.nodes if node.drug_target_eligible)

    def is_gate_open(self, gate_id: str) -> bool:
        return self.gate_map[gate_id].default_enabled

    def active_nodes(self) -> tuple[str, ...]:
        """Nodes with all declared evidence gates open (all closed in O-2)."""

        return tuple(
            node.node_id
            for node in self.nodes
            if node.gate_id is None or self.is_gate_open(node.gate_id)
        )

    def active_edges(self) -> tuple[EdgeSpec, ...]:
        active = set(self.active_nodes())
        return tuple(edge for edge in self.edges if edge.source in active and edge.target in active)

    def active_source_node_ids(self) -> tuple[str, ...]:
        incoming = {edge.target for edge in self.active_edges()}
        return tuple(node_id for node_id in self.active_nodes() if node_id not in incoming)

    def _ordered(self, reachable: set[str]) -> tuple[str, ...]:
        return tuple(node_id for node_id in self.node_ids if node_id in reachable)

    def downstream(self, node_id: str, *, active_only: bool = True) -> tuple[str, ...]:
        """Reachable downstream nodes in declared node order."""

        if node_id not in self.node_map:
            _wrong("E-MAP-001", "module/downstream", "a declared node", node_id)
        edges = self.active_edges() if active_only else self.edges
        adjacency: dict[str, list[str]] = {item: [] for item in self.node_ids}
        for edge in edges:
            adjacency[edge.source].append(edge.target)
        reached: set[str] = set()
        frontier = [node_id]
        while frontier:
            current = frontier.pop()
            for target in adjacency[current]:
                if target not in reached:
                    reached.add(target)
                    frontier.append(target)
        return self._ordered(reached)

    def upstream(self, node_id: str, *, active_only: bool = True) -> tuple[str, ...]:
        """Reachable upstream nodes in declared node order."""

        if node_id not in self.node_map:
            _wrong("E-MAP-001", "module/upstream", "a declared node", node_id)
        edges = self.active_edges() if active_only else self.edges
        reverse: dict[str, list[str]] = {item: [] for item in self.node_ids}
        for edge in edges:
            reverse[edge.target].append(edge.source)
        reached: set[str] = set()
        frontier = [node_id]
        while frontier:
            current = frontier.pop()
            for source in reverse[current]:
                if source not in reached:
                    reached.add(source)
                    frontier.append(source)
        return self._ordered(reached)

    def readouts_reached(
        self, node_id: str, *, active_only: bool = True
    ) -> tuple[str, ...]:
        reachable = set(self.downstream(node_id, active_only=active_only)) | {node_id}
        return tuple(
            readout.readout_id
            for readout in self.readouts
            if any(node in reachable for node in readout.nodes)
        )

    def upstream_of_readouts(
        self, readout_ids: Iterable[str], *, active_only: bool = True
    ) -> tuple[str, ...]:
        """Declared order sample of the union of upstream nodes of readouts."""

        selected = set(readout_ids)
        nodes: set[str] = set()
        for readout in self.readouts:
            if readout.readout_id not in selected:
                continue
            for node in readout.nodes:
                nodes.add(node)
                nodes.update(self.upstream(node, active_only=active_only))
        return self._ordered(nodes)

    def edges_within(self, node_ids: Iterable[str]) -> tuple[EdgeSpec, ...]:
        selected = set(node_ids)
        return tuple(
            edge
            for edge in self.active_edges()
            if edge.source in selected and edge.target in selected
        )

    # -- hashes ------------------------------------------------------------------

    @property
    def graph_hash(self) -> str:
        return stable_digest(
            {
                "module_id": self.module_id,
                "nodes": [node.to_dict() for node in self.nodes],
                "edges": [edge.to_dict() for edge in self.edges],
            }
        )

    @property
    def evidence_hash(self) -> str:
        return stable_digest({"records": [record.to_dict() for record in self.evidence]})

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "module_id": self.module_id,
            "label": self.label,
            "version": self.version,
            "derived_from": self.derived_from,
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "evidence": [record.to_dict() for record in self.evidence],
            "cell_inputs": [item.to_dict() for item in self.cell_inputs],
            "readouts": [item.to_dict() for item in self.readouts],
            "context_gates": [gate.to_dict() for gate in self.context_gates],
            "feedback_solutions": [item.to_dict() for item in self.feedback_solutions],
            "scope_exclusions": list(self.scope_exclusions),
            "graph_hash": self.graph_hash,
            "evidence_hash": self.evidence_hash,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


# ---------------------------------------------------------------------------
# Crosstalk candidates (declared closed until verified evidence exists)


@dataclass(frozen=True)
class CrosstalkCandidate:
    """One cross-module candidate edge; closed by default (design §3.3)."""

    candidate_id: str
    source_module: str
    target_module: str
    source_node: str
    target_node: str
    sign: int
    mechanism: str
    evidence_id: str
    context: str
    evidence_verified: bool = False
    enabled: bool = False
    required_comparison: str = "preregistered_train_only_on_off_with_module_isolation"

    def __post_init__(self) -> None:
        _text(self.candidate_id, "crosstalk/candidate_id", pattern=_LOWER_ID)
        _text(self.source_module, "crosstalk/source_module", pattern=_IDENTIFIER)
        _text(self.target_module, "crosstalk/target_module", pattern=_IDENTIFIER)
        if self.source_module == self.target_module:
            _wrong("E-SCHEMA-001", "crosstalk/target_module", "a different module", self.target_module)
        _text(self.source_node, "crosstalk/source_node", pattern=_NODE_ID)
        _text(self.target_node, "crosstalk/target_node", pattern=_NODE_ID)
        if isinstance(self.sign, bool) or self.sign not in (1, -1):
            _wrong("E-SCHEMA-001", "crosstalk/sign", [1, -1], self.sign)
        _text(self.mechanism, "crosstalk/mechanism")
        _text(self.evidence_id, "crosstalk/evidence_id", pattern=_LOWER_ID)
        if self.context not in CONTEXTS:
            _wrong("E-CONTEXT-001", "crosstalk/context", sorted(CONTEXTS), self.context)
        _boolean(self.evidence_verified, "crosstalk/evidence_verified")
        _boolean(self.enabled, "crosstalk/enabled")
        if self.required_comparison not in CROSSTALK_COMPARISONS:
            _wrong(
                "E-EVIDENCE-001",
                "crosstalk/required_comparison",
                sorted(CROSSTALK_COMPARISONS),
                self.required_comparison,
            )
        if self.enabled and not self.evidence_verified:
            _wrong(
                "E-EVIDENCE-001",
                f"crosstalk/{self.candidate_id}/enabled",
                False,
                True,
                remedy="A crosstalk candidate stays closed until its evidence is verified; co-expression is never enough.",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "source_module": self.source_module,
            "target_module": self.target_module,
            "source_node": self.source_node,
            "target_node": self.target_node,
            "sign": self.sign,
            "mechanism": self.mechanism,
            "evidence_id": self.evidence_id,
            "context": self.context,
            "evidence_verified": self.evidence_verified,
            "enabled": self.enabled,
            "required_comparison": self.required_comparison,
        }


@dataclass(frozen=True)
class CrosstalkPolicy:
    """Declared policy for cross-module edges (design §3.3)."""

    default_off: bool = True
    requires_evidence: bool = True
    requires_preregistered_comparison: bool = True
    allows_coexpression_only: bool = False
    requires_module_isolation_negative_control: bool = True

    def __post_init__(self) -> None:
        for name in (
            "default_off",
            "requires_evidence",
            "requires_preregistered_comparison",
            "allows_coexpression_only",
            "requires_module_isolation_negative_control",
        ):
            _boolean(getattr(self, name), f"crosstalk_policy/{name}")
        required = {
            "default_off": True,
            "requires_evidence": True,
            "requires_preregistered_comparison": True,
            "allows_coexpression_only": False,
            "requires_module_isolation_negative_control": True,
        }
        for name, expected in required.items():
            actual = getattr(self, name)
            if actual is not expected:
                _wrong(
                    "E-EVIDENCE-001",
                    f"crosstalk_policy/{name}",
                    expected,
                    actual,
                    remedy="The Stage O crosstalk policy is frozen; widening it needs a new design.",
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_off": self.default_off,
            "requires_evidence": self.requires_evidence,
            "requires_preregistered_comparison": self.requires_preregistered_comparison,
            "allows_coexpression_only": self.allows_coexpression_only,
            "requires_module_isolation_negative_control": self.requires_module_isolation_negative_control,
        }


@dataclass(frozen=True)
class GraphScope:
    """Declared claim boundary of the frozen Stage O-2 graph layer."""

    frozen_structure: bool = True
    black_box: bool = False
    network_access: bool = False
    per_cell_free_parameters: bool = False
    time_resolved: bool = False
    crosstalk_default_off: bool = True

    def __post_init__(self) -> None:
        required = {
            "frozen_structure": True,
            "black_box": False,
            "network_access": False,
            "per_cell_free_parameters": False,
            "time_resolved": False,
            "crosstalk_default_off": True,
        }
        for name, expected in required.items():
            actual = getattr(self, name)
            _boolean(actual, f"scope/{name}")
            if actual is not expected:
                _wrong(
                    "E-EVIDENCE-001",
                    f"scope/{name}",
                    expected,
                    actual,
                    remedy="The Stage O-2 graph scope is fixed.",
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "frozen_structure": self.frozen_structure,
            "black_box": self.black_box,
            "network_access": self.network_access,
            "per_cell_free_parameters": self.per_cell_free_parameters,
            "time_resolved": self.time_resolved,
            "crosstalk_default_off": self.crosstalk_default_off,
        }


# ---------------------------------------------------------------------------
# Audits (topology findings, not exceptions: failed modules may still be audited)


@dataclass(frozen=True)
class AuditFinding:
    """One blocking topology/semantic finding with a registered error code."""

    code: str
    module_id: str
    object_ref: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "module_id": self.module_id,
            "object_ref": self.object_ref,
            "message": self.message,
        }


@dataclass(frozen=True)
class ModuleAudit:
    """Topological audit of one module (active subgraph, gates applied)."""

    module_id: str
    graph_hash: str
    node_count: int
    edge_count: int
    active_node_count: int
    active_edge_count: int
    readout_ids: tuple[str, ...]
    findings: tuple[AuditFinding, ...]
    closed_gate_ids: tuple[str, ...]
    drug_target_ids: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(finding.code for finding in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_id": self.module_id,
            "graph_hash": self.graph_hash,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "active_node_count": self.active_node_count,
            "active_edge_count": self.active_edge_count,
            "readout_ids": list(self.readout_ids),
            "findings": [finding.to_dict() for finding in self.findings],
            "closed_gate_ids": list(self.closed_gate_ids),
            "drug_target_ids": list(self.drug_target_ids),
        }


def audit_module(module: ModuleGraph) -> ModuleAudit:
    """Audit active-path closure of one frozen module.

    A module passes only when every active node is reachable from a declared
    source, every active node can reach a declared readout, no non-readout
    active node is a dead end, every readout has an upstream dependency, and
    every declared drug-target node reaches at least one readout.
    """

    findings: list[AuditFinding] = []
    active_nodes = set(module.active_nodes())
    active_edges = module.active_edges()
    incoming = {edge.target for edge in active_edges}
    readout_nodes = set(module.readout_node_ids)
    sources = set(module.active_source_node_ids())
    reachable_from_source: set[str] = set()
    frontier = list(sources)
    while frontier:
        current = frontier.pop()
        reachable_from_source.add(current)
        for node in module.downstream(current):
            if node not in reachable_from_source:
                reachable_from_source.add(node)
                frontier.append(node)
    for node_id in module.node_ids:
        if node_id not in active_nodes:
            continue
        if node_id not in reachable_from_source:
            findings.append(
                AuditFinding(
                    code="E-MAP-001",
                    module_id=module.module_id,
                    object_ref=node_id,
                    message="active node is not reachable from any declared source",
                )
            )
        if not module.readouts_reached(node_id):
            findings.append(
                AuditFinding(
                    code="E-MAP-001",
                    module_id=module.module_id,
                    object_ref=node_id,
                    message="active node cannot reach any declared readout (unclosed path)",
                )
            )
        if node_id not in readout_nodes and not any(
            edge.source == node_id for edge in active_edges
        ):
            findings.append(
                AuditFinding(
                    code="E-MAP-001",
                    module_id=module.module_id,
                    object_ref=node_id,
                    message="non-readout active node has no outgoing edge (dead end)",
                )
            )
        if node_id in readout_nodes and node_id not in incoming:
            findings.append(
                AuditFinding(
                    code="E-MAP-001",
                    module_id=module.module_id,
                    object_ref=node_id,
                    message="readout node has no active upstream dependency",
                )
            )
        if module.node_map[node_id].drug_target_eligible and not module.readouts_reached(node_id):
            findings.append(
                AuditFinding(
                    code="E-EVIDENCE-001",
                    module_id=module.module_id,
                    object_ref=node_id,
                    message="eligible drug target cannot reach any declared readout",
                )
            )
    for cell_input in module.cell_inputs:
        consumers = [
            node.node_id
            for node in module.nodes
            if any(item.kind == "cell" and item.ref == cell_input.input_id for item in node.inputs)
        ]
        if not consumers:
            findings.append(
                AuditFinding(
                    code="E-MAP-001",
                    module_id=module.module_id,
                    object_ref=cell_input.input_id,
                    message="declared cell-line input is not consumed by any node",
                )
            )
    return ModuleAudit(
        module_id=module.module_id,
        graph_hash=module.graph_hash,
        node_count=len(module.nodes),
        edge_count=len(module.edges),
        active_node_count=len(active_nodes),
        active_edge_count=len(active_edges),
        readout_ids=tuple(item.readout_id for item in module.readouts),
        findings=tuple(findings),
        closed_gate_ids=tuple(gate.gate_id for gate in module.context_gates if not gate.default_enabled),
        drug_target_ids=module.drug_target_node_ids,
    )


# ---------------------------------------------------------------------------
# Frozen module builders
#
# Helpers keep the declarations readable; every default is a declared scale
# convention, never a fitted value.


def _cell(input_id: str, gene: str, feature_kind: str, *, gating: bool, description: str) -> CellInputRequirement:
    return CellInputRequirement(
        input_id=input_id,
        gene=gene,
        feature_kind=feature_kind,
        gating=gating,
        description=description,
    )


def _node_input_cell(input_id: str, role: str) -> NodeInput:
    return NodeInput(kind="cell", ref=input_id, role=role)


def _node_input_node(node_id: str, role: str) -> NodeInput:
    return NodeInput(kind="node", ref=node_id, role=role)


def _node(
    node_id: str,
    label: str,
    role: str,
    molecular_state: str,
    compartment: str,
    unit: str,
    inputs: tuple[NodeInput, ...],
    update_rule: str,
    members: tuple[str, ...],
    description: str,
    *,
    merge_rationale: str = "",
    lost_information: str = "",
    scale: str = "reference_drive",
    threshold: str | None = None,
    gate: str | None = None,
    target: bool = False,
) -> NodeSpec:
    return NodeSpec(
        node_id=node_id,
        label=label,
        role=role,
        molecular_state=molecular_state,
        compartment=compartment,
        unit=unit,
        inputs=inputs,
        update_rule=update_rule,
        merged_members=members,
        description=description,
        scale_parameter=scale,
        merge_rationale=merge_rationale,
        lost_information=lost_information,
        threshold_parameter=threshold,
        gate_id=gate,
        drug_target_eligible=target,
    )


def _edge(
    edge_id: str,
    source: str,
    target: str,
    mechanism_class: str,
    mechanism: str,
    evidence_id: str,
    *,
    context: str = "generic",
    feedback: bool = False,
    weight: str = "edge_unit_stoichiometry",
) -> EdgeSpec:
    return EdgeSpec(
        edge_id=edge_id,
        source=source,
        target=target,
        sign=EDGE_MECHANISM_SIGNS[mechanism_class],
        mechanism_class=mechanism_class,
        mechanism=mechanism,
        evidence_id=evidence_id,
        context=context,
        is_feedback=feedback,
        weight_parameter=weight,
    )


def _evidence(
    evidence_id: str,
    kind: str,
    stable_id: str,
    display_name: str,
    locator: str,
    summary: str,
    *,
    taxon: int | None = None,
) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=evidence_id,
        kind=kind,
        stable_id=stable_id,
        release=UNRESOLVED_RELEASE,
        display_name=display_name,
        locator=locator,
        summary=summary,
        resolution="design_pointer",
        taxon=taxon,
        verified=False,
    )


# ---------------------------------------------------------------------------
# ERK/MAPK module (exact Stage N-1 parity)


def _build_erk_module() -> ModuleGraph:
    n1 = stage_n.PATHWAY_MODULE
    cells = (
        _cell("erk_egfr_expression_z", "EGFR", "expression", gating=False,
              description="EGFR expression proxy standardised on training cells; enters the EGFR availability node."),
        _cell("erk_braf_hotspot", "BRAF", "hotspot", gating=False,
              description="Frozen BRAF hotspot call; absence means not_called_mutated (never wild-type)."),
        _cell("erk_kras_hotspot", "KRAS", "hotspot", gating=False,
              description="Frozen KRAS hotspot call; absence means not_called_mutated (never wild-type)."),
        _cell("erk_nras_hotspot", "NRAS", "hotspot", gating=False,
              description="Frozen NRAS hotspot call; absence means not_called_mutated (never wild-type)."),
        _cell("erk_braf_expression_z", "BRAF", "expression", gating=False,
              description="BRAF expression proxy; Stage N-1 fixed its v1 coefficient at zero and O keeps the proxy on the RAF node, not as a fitted coefficient."),
        _cell("erk_raf1_expression_z", "RAF1", "expression", gating=False,
              description="RAF1 expression proxy entering the merged RAF node."),
        _cell("erk_map2k1_expression_z", "MAP2K1", "expression", gating=False,
              description="MAP2K1 expression proxy entering the merged MEK node."),
        _cell("erk_mapk1_expression_z", "MAPK1", "expression", gating=False,
              description="MAPK1 expression proxy entering the merged ERK node."),
        _cell("erk_mapk3_expression_z", "MAPK3", "expression", gating=False,
              description="MAPK3 expression proxy entering the merged ERK node."),
        _cell("erk_dusp6_expression_z", "DUSP6", "expression", gating=False,
              description="DUSP6 expression proxy entering the negative-feedback node."),
    )
    evidence = (
        _evidence("erk_egfr_ras", "reactome_entry", "R-HSA-5673001",
                  "EGFR signalling to RAS", "design §3.1 ERK row; entry R-HSA-5673001 is a locator only",
                  "Receptor tyrosine kinase input promotes RAS guanine-nucleotide exchange.", taxon=9606),
        _evidence("erk_ras_raf", "reactome_entry", "R-HSA-5673001",
                  "RAS recruits RAF", "design §3.1 ERK row; entry R-HSA-5673001 is a locator only",
                  "GTP-bound RAS recruits and activates RAF.", taxon=9606),
        _evidence("erk_raf_mek", "reactome_entry", "R-HSA-5673001",
                  "RAF phosphorylates MEK", "design §3.1 ERK row; entry R-HSA-5673001 is a locator only",
                  "RAF kinase activity phosphorylates and activates MEK.", taxon=9606),
        _evidence("erk_mek_erk", "reactome_entry", "R-HSA-5673001",
                  "MEK phosphorylates ERK", "design §3.1 ERK row; entry R-HSA-5673001 is a locator only",
                  "MEK kinase activity phosphorylates and activates ERK.", taxon=9606),
        _evidence("erk_erk_dusp6", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "ERK induces DUSP6", "design §3.1 ERK row: ERK→DUSP6 induction",
                  "ERK activity transcriptionally induces the DUSP6 phosphatase."),
        _evidence("erk_dusp6_erk", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "DUSP6 inhibits ERK", "design §3.1 ERK row: DUSP6 -| ERK feedback",
                  "DUSP6 dephosphorylates ERK and closes the declared negative-feedback loop."),
        _evidence("stage_n_erk_parity", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "Stage N-1 ERK parity", "Stage N-1 six nodes and edge signs are reused unchanged",
                  "O reuses the frozen Stage N-1 ERK module structure node-for-node and edge-for-edge."),
    )
    nodes = (
        _node("EGFR", "EGFR", "receptor", "receptor_activity", "plasma_membrane", "dimensionless",
              (_node_input_cell("erk_egfr_expression_z", "modifier"),), "direct_state", ("EGFR",),
              "Receptor tyrosine kinase input; availability is the standardised expression proxy."),
        _node("RAS_GTP", "RAS-GTP", "gtpase", "gtpase_activity", "cytosol", "dimensionless",
              (
                  _node_input_node("EGFR", "activation"),
                  _node_input_cell("erk_kras_hotspot", "modifier"),
                  _node_input_cell("erk_nras_hotspot", "modifier"),
              ),
              "opposing_drive", ("KRAS", "NRAS"),
              "Active GTP-bound RAS; HRAS is not mapped in the first version.",
              merge_rationale="KRAS and NRAS share the active-GTP node in the frozen module.",
              lost_information="KRAS/NRAS allele-specific differences are not distinguished; no drug may rely on the distinction."),
        _node("RAF", "RAF", "kinase", "kinase_activity", "cytosol", "dimensionless",
              (
                  _node_input_node("RAS_GTP", "activation"),
                  _node_input_cell("erk_braf_hotspot", "modifier"),
                  _node_input_cell("erk_braf_expression_z", "modifier"),
                  _node_input_cell("erk_raf1_expression_z", "modifier"),
              ),
              "opposing_drive", ("BRAF", "RAF1"),
              "RAF family kinase node.",
              merge_rationale="BRAF and RAF1 are merged into the RAF kinase node of the frozen Stage N-1 graph.",
              lost_information="BRAF-vs-RAF1 selectivity and RAF dimerisation are not distinguished; monomer-selective RAF drugs stop at the mapping gate.",
              target=True),
        _node("MEK", "MEK", "kinase", "kinase_activity", "cytosol", "dimensionless",
              (
                  _node_input_node("RAF", "activation"),
                  _node_input_cell("erk_map2k1_expression_z", "modifier"),
              ),
              "opposing_drive", ("MAP2K1", "MAP2K2"),
              "MEK1/MEK2 dual-specificity kinase node.",
              merge_rationale="MEK1 and MEK2 are merged into the MEK kinase node of the frozen Stage N-1 graph.",
              lost_information="MEK1/MEK2 isoform differences are not distinguished.",
              target=True),
        _node("ERK", "ERK", "kinase", "kinase_activity", "cytosol", "dimensionless",
              (
                  _node_input_node("MEK", "activation"),
                  _node_input_node("DUSP6", "inhibition"),
                  _node_input_cell("erk_mapk1_expression_z", "modifier"),
                  _node_input_cell("erk_mapk3_expression_z", "modifier"),
              ),
              "opposing_drive", ("MAPK1", "MAPK3"),
              "ERK1/ERK2 terminal kinase node; module proliferation readout.",
              merge_rationale="ERK1 and ERK2 are merged into the terminal ERK node of the frozen Stage N-1 graph.",
              lost_information="ERK1/ERK2 isoform differences are not distinguished."),
        _node("DUSP6", "DUSP6", "phosphatase", "phosphatase_activity", "cytosol", "dimensionless",
              (
                  _node_input_node("ERK", "production"),
                  _node_input_cell("erk_dusp6_expression_z", "modifier"),
              ),
              "linear_transcription", ("DUSP6",),
              "ERK-inducible dual-specificity phosphatase closing the negative-feedback loop."),
    )
    edges = tuple(
        EdgeSpec(
            edge_id=n1_edge.edge_id,
            source=n1_edge.source,
            target=n1_edge.target,
            sign=n1_edge.sign,
            mechanism_class=n1_edge.effect,
            mechanism=n1_edge.mechanism,
            evidence_id={
                "EGFR_ACTIVATES_RAS_GTP": "erk_egfr_ras",
                "RAS_GTP_ACTIVATES_RAF": "erk_ras_raf",
                "RAF_ACTIVATES_MEK": "erk_raf_mek",
                "MEK_ACTIVATES_ERK": "erk_mek_erk",
                "ERK_INDUCES_DUSP6": "erk_erk_dusp6",
                "DUSP6_INHIBITS_ERK": "erk_dusp6_erk",
            }[n1_edge.edge_id],
            context="generic",
            is_feedback=n1_edge.is_feedback,
            weight_parameter=(
                "erk_dusp6_feedback_gain"
                if n1_edge.edge_id == "DUSP6_INHIBITS_ERK"
                else "edge_unit_stoichiometry"
            ),
        )
        for n1_edge in n1.edges
    )
    readouts = (
        ReadoutSpec(
            readout_id="erk_proliferation_drive",
            label="ERK proliferation drive",
            role="proliferation",
            nodes=("ERK",),
            amplitude_parameter="readout_proliferation_amplitude",
            description="Terminal ERK node is the declared proliferation exit of the ERK module.",
            sign_convention="higher ERK activity increases the relative proliferation drive",
        ),
    )
    return ModuleGraph(
        schema=MODULE_GRAPH_SCHEMA,
        module_id=n1.module_id,
        label="ERK/MAPK module (Stage N-1 parity: EGFR-RAS-RAF-MEK-ERK with DUSP6 feedback)",
        version=n1.version,
        nodes=nodes,
        edges=edges,
        evidence=evidence,
        cell_inputs=cells,
        readouts=readouts,
        context_gates=(),
        feedback_solutions=(
            FeedbackSolution(
                solution_id="erk_dusp6_fixed_point",
                cycle_nodes=("ERK", "DUSP6"),
                feedback_edges=("DUSP6_INHIBITS_ERK",),
                method="bounded_contraction_fixed_point",
                max_iterations=100,
                tolerance=1e-9,
            ),
        ),
        scope_exclusions=(
            "time_resolved_dynamics_not_modelled",
            "raf_dimerisation_not_modelled",
            "absolute_concentration_not_claimed",
        ),
        derived_from="cytoweave.stage_n_pathways.PATHWAY_MODULE",
    )


# ---------------------------------------------------------------------------
# PI3K/AKT module


def _build_pi3k_module() -> ModuleGraph:
    cells = (
        _cell("pi3k_rtk_expression_z", "EGFR", "expression", gating=False,
              description="RTK expression proxy entering the RTK input node."),
        _cell("pi3k_pik3ca_activation", "PIK3CA", "hotspot", gating=False,
              description="Frozen PIK3CA activating-hotspot call; absence means not_called_mutated."),
        _cell("pi3k_pik3cb_expression_z", "PIK3CB", "expression", gating=False,
              description="PIK3CB expression proxy for the evidence-gated beta branch."),
        _cell("pi3k_pten_functional_state", "PTEN", "functional_state", gating=True,
              description="Declared PTEN functional state (loss-of-function / intact); a gating input that cannot be mean-imputed."),
    )
    evidence = (
        _evidence("pi3k_rtk_activates_pi3k", "reactome_entry", "R-HSA-109704",
                  "PI3K signalling entry", "design §3.1 PI3K/AKT row; entry R-HSA-109704 is a locator only",
                  "RTK activity activates class-I PI3K at the membrane.", taxon=9606),
        _evidence("pi3k_pip2_to_pip3", "reactome_entry", "R-HSA-109699",
                  "PIP2 to PIP3 conversion", "design §3.1 PI3K/AKT row; reaction R-HSA-109699 is a locator only",
                  "PI3K alpha/beta convert the membrane PIP2 pool to PIP3.", taxon=9606),
        _evidence("pi3k_pten_reverse", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "PTEN reverse conversion", "design §3.1 PI3K/AKT row: PTEN reverse conversion",
                  "PTEN dephosphorylates PIP3 back to PIP2; the declared total phospholipid pool is one."),
        _evidence("pi3k_beta_branch_context", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "PI3K beta branch evidence gate", "design §3.1 PI3K/AKT row: beta branch opens only with evidence",
                  "The PI3K beta branch may open only in an evidence-supported cell context and never on a fitting residual."),
        _evidence("pi3k_pip3_recruits", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "PIP3 recruitment of PDK1 and mTORC2", "design §3.1 PI3K/AKT row",
                  "PIP3 recruits AKT, PDK1 and mTORC2 to the membrane."),
        _evidence("pi3k_akt_joint_activation", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "PDK1 and mTORC2 jointly activate AKT", "design §3.1 PI3K/AKT row",
                  "PDK1 and mTORC2 are jointly required for full AKT activation."),
    )
    gates = (
        ContextGate(
            gate_id="beta_branch_evidence",
            label="PI3K beta branch evidence gate",
            description="The PI3K beta branch is declared closed until a verified cell-context evidence record exists.",
            evidence_id="pi3k_beta_branch_context",
            required_verified_evidence=True,
            default_enabled=False,
            context="beta_branch_evidence_gated",
        ),
    )
    nodes = (
        _node("RTK", "RTK", "receptor", "receptor_activity", "plasma_membrane", "dimensionless",
              (_node_input_cell("pi3k_rtk_expression_z", "modifier"),), "direct_state", ("EGFR",),
              "Receptor tyrosine kinase input at the plasma membrane."),
        _node("PI3K_ALPHA", "PI3K alpha", "kinase", "kinase_activity", "plasma_membrane", "dimensionless",
              (
                  _node_input_node("RTK", "activation"),
                  _node_input_cell("pi3k_pik3ca_activation", "modifier"),
              ),
              "opposing_drive", ("PIK3CA",),
              "PI3K alpha catalytic node; the only declared PI3K drug target of the first version.",
              target=True),
        _node("PI3K_BETA", "PI3K beta", "kinase", "kinase_activity", "plasma_membrane", "dimensionless",
              (
                  _node_input_node("RTK", "activation"),
                  _node_input_cell("pi3k_pik3cb_expression_z", "modifier"),
              ),
              "opposing_drive", ("PIK3CB",),
              "PI3K beta catalytic node of the evidence-gated branch; frozen closed in O-2.",
              gate="beta_branch_evidence"),
        _node("PIP3", "PIP3", "signal", "second_messenger_pool", "plasma_membrane", "fraction_of_pool",
              (
                  _node_input_node("PI3K_ALPHA", "production"),
                  _node_input_node("PI3K_BETA", "production"),
                  _node_input_node("PTEN", "removal"),
              ),
              "production_removal_ratio", (),
              "Membrane PIP3 fraction; the declared total phospholipid pool is one and PTEN consumes PIP3.",
              scale="pi3k_phospholipid_pool"),
        _node("PTEN", "PTEN", "phosphatase", "phosphatase_activity", "plasma_membrane", "dimensionless",
              (_node_input_cell("pi3k_pten_functional_state", "functional_state"),),
              "direct_state", ("PTEN",),
              "PTEN functional state; loss increases PIP3 by removing the reverse-conversion flux, not by a direct death edge."),
        _node("PDK1", "PDK1", "kinase", "kinase_activity", "cytosol", "dimensionless",
              (_node_input_node("PIP3", "recruitment"),), "opposing_drive", ("PDPK1",),
              "PDK1 recruited to the membrane by PIP3."),
        _node("MTORC2", "mTORC2", "complex", "kinase_complex_activity", "cytosol", "dimensionless",
              (_node_input_node("PIP3", "recruitment"),), "opposing_drive", ("MTOR", "RICTOR"),
              "mTORC2 complex recruited to the membrane by PIP3.",
              merge_rationale="The mTORC2 holoenzyme is represented as one active complex.",
              lost_information="MTOR/rictor subunit stoichiometry and isoform composition are not distinguished."),
        _node("AKT", "AKT", "kinase", "kinase_activity", "cytosol", "dimensionless",
              (
                  _node_input_node("PIP3", "recruitment"),
                  _node_input_node("PDK1", "activation"),
                  _node_input_node("MTORC2", "activation"),
              ),
              "bounded_product", ("AKT1", "AKT2", "AKT3"),
              "AKT survival node; joint PIP3/PDK1/mTORC2 activation is the declared survival exit.",
              merge_rationale="AKT1/2/3 are merged into the AKT survival node.",
              lost_information="AKT isoform-specific pharmacology is not distinguished; a pan-AKT drug cannot be mapped onto the PI3K alpha node."),
    )
    edges = (
        _edge("RTK_ACTIVATES_PI3K_ALPHA", "RTK", "PI3K_ALPHA", "activation",
              "RTK activity activates PI3K alpha at the membrane.", "pi3k_rtk_activates_pi3k"),
        _edge("RTK_ACTIVATES_PI3K_BETA", "RTK", "PI3K_BETA", "activation",
              "RTK activity activates PI3K beta only inside the evidence-gated branch.", "pi3k_beta_branch_context",
              context="beta_branch_evidence_gated"),
        _edge("PI3K_ALPHA_PRODUCES_PIP3", "PI3K_ALPHA", "PIP3", "production",
              "PI3K alpha converts the PIP2 pool to PIP3.", "pi3k_pip2_to_pip3"),
        _edge("PI3K_BETA_PRODUCES_PIP3", "PI3K_BETA", "PIP3", "production",
              "PI3K beta converts the PIP2 pool to PIP3 inside the evidence-gated branch.", "pi3k_beta_branch_context",
              context="beta_branch_evidence_gated"),
        _edge("PTEN_REMOVES_PIP3", "PTEN", "PIP3", "removal",
              "PTEN dephosphorylates PIP3 back to PIP2 (reverse conversion).", "pi3k_pten_reverse",
              weight="pi3k_pten_consumption_gain"),
        _edge("PIP3_RECRUITS_PDK1", "PIP3", "PDK1", "recruitment",
              "PIP3 recruits PDK1 to the membrane.", "pi3k_pip3_recruits"),
        _edge("PIP3_RECRUITS_MTORC2", "PIP3", "MTORC2", "recruitment",
              "PIP3 recruits mTORC2 to the membrane.", "pi3k_pip3_recruits"),
        _edge("PIP3_RECRUITS_AKT", "PIP3", "AKT", "recruitment",
              "PIP3 recruits AKT to the membrane.", "pi3k_pip3_recruits"),
        _edge("PDK1_ACTIVATES_AKT", "PDK1", "AKT", "activation",
              "PDK1 phosphorylates and activates AKT.", "pi3k_akt_joint_activation"),
        _edge("MTORC2_ACTIVATES_AKT", "MTORC2", "AKT", "activation",
              "mTORC2 phosphorylates and activates AKT.", "pi3k_akt_joint_activation"),
    )
    readouts = (
        ReadoutSpec(
            readout_id="akt_survival_drive",
            label="AKT survival drive",
            role="survival",
            nodes=("AKT",),
            amplitude_parameter="readout_proliferation_amplitude",
            description="AKT node is the declared survival exit of the PI3K/AKT module.",
            sign_convention="higher AKT activity increases the relative survival drive",
        ),
    )
    return ModuleGraph(
        schema=MODULE_GRAPH_SCHEMA,
        module_id="pi3k_akt_pathway",
        label="PI3K/AKT module (RTK-PI3K alpha/beta-PIP3-AKT with PTEN reverse conversion)",
        version=GRAPH_VERSION,
        nodes=nodes,
        edges=edges,
        evidence=evidence,
        cell_inputs=cells,
        readouts=readouts,
        context_gates=gates,
        feedback_solutions=(),
        scope_exclusions=(
            "time_resolved_dynamics_not_modelled",
            "beta_branch_closed_pending_verified_context_evidence",
            "absolute_concentration_not_claimed",
        ),
    )


# ---------------------------------------------------------------------------
# CDK4/6-RB1 module


def _build_cdk_module() -> ModuleGraph:
    cells = (
        _cell("cdk_ccnd1_expression_z", "CCND1", "expression", gating=False,
              description="CCND1 expression proxy entering the Cyclin D availability node."),
        _cell("cdk_cdk4_expression_z", "CDK4", "expression", gating=False,
              description="CDK4 expression proxy entering the merged CDK4/6 node."),
        _cell("cdk_cdk6_expression_z", "CDK6", "expression", gating=False,
              description="CDK6 expression proxy entering the merged CDK4/6 node."),
        _cell("cdk_cdkn2a_expression_z", "CDKN2A", "expression", gating=False,
              description="CDKN2A expression proxy for p16; a gene proxy only, p14ARF is not distinguished."),
        _cell("cdk_rb1_available_pool", "RB1", "functional_state", gating=True,
              description="Declared RB1 available pool; biallelic inactivation sets it to zero and it cannot be mean-imputed."),
    )
    evidence = (
        _evidence("cdk_g1s_entry", "reactome_entry", "R-HSA-69206",
                  "G1/S transition entry", "design §3.1 CDK4/6-RB1 row; entry R-HSA-69206 is a locator only",
                  "The G1/S transition is the declared module boundary.", taxon=9606),
        _evidence("cdk_cyclin_cdk_assembly", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "Cyclin D assembles with CDK4/6", "design §3.1 CDK4/6-RB1 row",
                  "Cyclin D and CDK4/6 form the active kinase complex."),
        _evidence("cdk_p16_inhibits_complex", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "p16 inhibits the Cyclin D-CDK4/6 complex", "design §3.1 CDK4/6-RB1 row",
                  "p16 inhibits the active Cyclin D-CDK4/6 complex."),
        _evidence("cdk_rb_phosphorylation", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "CDK4/6 phosphorylates RB", "design §3.1 CDK4/6-RB1 row",
                  "Complex kinase activity phosphorylates RB and lowers the active RB pool."),
        _evidence("cdk_rb_e2f", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "Active RB inhibits E2F", "design §3.1 CDK4/6-RB1 row",
                  "Active RB restrains E2F-driven G1/S transcription."),
    )
    nodes = (
        _node("CYCLIN_D", "Cyclin D", "protein", "protein_availability", "cytosol", "dimensionless",
              (_node_input_cell("cdk_ccnd1_expression_z", "modifier"),), "direct_state", ("CCND1",),
              "Cyclin D availability node."),
        _node("CDK46", "CDK4/6", "kinase", "kinase_activity", "cytosol", "dimensionless",
              (
                  _node_input_cell("cdk_cdk4_expression_z", "modifier"),
                  _node_input_cell("cdk_cdk6_expression_z", "modifier"),
              ),
              "opposing_drive", ("CDK4", "CDK6"),
              "CDK4/CDK6 kinase node; the declared CDK4/6 drug target.",
              merge_rationale="CDK4 and CDK6 are merged into one kinase node.",
              lost_information="CDK4-vs-CDK6 selectivity is not distinguished; pan-CDK drugs are refused at the mapping gate.",
              target=True),
        _node("P16", "p16", "gate", "protein_availability", "cytosol", "dimensionless",
              (_node_input_cell("cdk_cdkn2a_expression_z", "modifier"),), "direct_state", ("CDKN2A",),
              "p16 availability from the CDKN2A gene proxy; p14ARF is a different protein and is not modelled."),
        _node("CYCLIN_CDK_COMPLEX", "Cyclin D-CDK4/6 complex", "complex", "kinase_complex_activity",
              "cytosol", "dimensionless",
              (
                  _node_input_node("CYCLIN_D", "assembly"),
                  _node_input_node("CDK46", "assembly"),
                  _node_input_node("P16", "inhibition"),
              ),
              "bounded_product", ("CCND1", "CDK4", "CDK6"),
              "Active Cyclin D-CDK4/6 complex; assembly requires Cyclin D and CDK4/6 and is inhibited by p16.",
              merge_rationale="The assembled holoenzyme is represented as one active complex.",
              lost_information="Subunit stoichiometry and complex lifetime are not distinguished."),
        _node("RB_ACTIVE", "Active RB", "pool", "pool_fraction", "nucleus", "fraction_of_pool",
              (
                  _node_input_cell("cdk_rb1_available_pool", "available_pool"),
                  _node_input_node("CYCLIN_CDK_COMPLEX", "inhibition"),
              ),
              "pool_partition", ("RB1",),
              "Active RB pool: RB_active + RB_phosphorylated = RB_available; a zero pool cannot be phosphorylated.",
              scale="cdk_rb_pool_reference"),
        _node("E2F", "E2F", "transcription_factor", "transcription_factor_activity", "nucleus",
              "dimensionless", (_node_input_node("RB_ACTIVE", "inhibition"),), "release_from_inhibition",
              ("E2F1", "E2F2", "E2F3"),
              "E2F transcription-factor node; active RB inhibition releases E2F-driven G1/S progression.",
              merge_rationale="E2F1/2/3 activator isoforms are merged into one E2F node.",
              lost_information="E2F isoform-specific control is not distinguished."),
    )
    edges = (
        _edge("CYCLIN_D_ASSEMBLES_COMPLEX", "CYCLIN_D", "CYCLIN_CDK_COMPLEX", "assembly",
              "Cyclin D assembles with CDK4/6 into the active complex.", "cdk_cyclin_cdk_assembly"),
        _edge("CDK46_ASSEMBLES_COMPLEX", "CDK46", "CYCLIN_CDK_COMPLEX", "assembly",
              "CDK4/6 assembles with Cyclin D into the active complex.", "cdk_cyclin_cdk_assembly"),
        _edge("P16_INHIBITS_COMPLEX", "P16", "CYCLIN_CDK_COMPLEX", "inhibition",
              "p16 inhibits the Cyclin D-CDK4/6 complex.", "cdk_p16_inhibits_complex"),
        _edge("CYCLIN_CDK_PHOSPHORYLATES_RB", "CYCLIN_CDK_COMPLEX", "RB_ACTIVE", "inhibition",
              "Complex kinase activity phosphorylates RB and lowers the active RB pool.", "cdk_rb_phosphorylation",
              weight="cdk_rb_phosphorylation_gain"),
        _edge("RB_ACTIVE_INHIBITS_E2F", "RB_ACTIVE", "E2F", "inhibition",
              "Active RB restrains E2F-driven G1/S transcription.", "cdk_rb_e2f"),
    )
    readouts = (
        ReadoutSpec(
            readout_id="e2f_g1s_drive",
            label="E2F G1/S drive",
            role="proliferation",
            nodes=("E2F",),
            amplitude_parameter="readout_proliferation_amplitude",
            description="E2F node is the declared G1/S proliferation exit of the CDK4/6-RB1 module.",
            sign_convention="higher E2F activity increases the relative G1/S drive",
        ),
    )
    return ModuleGraph(
        schema=MODULE_GRAPH_SCHEMA,
        module_id="cdk4_6_rb1_pathway",
        label="CDK4/6-RB1 module (Cyclin D-CDK4/6-RB-E2F with p16 inhibition)",
        version=GRAPH_VERSION,
        nodes=nodes,
        edges=edges,
        evidence=evidence,
        cell_inputs=cells,
        readouts=readouts,
        context_gates=(),
        feedback_solutions=(),
        scope_exclusions=(
            "time_resolved_dynamics_not_modelled",
            "p14arf_and_cdkn2a_deletion_not_resolved_from_expression",
            "absolute_concentration_not_claimed",
        ),
    )


# ---------------------------------------------------------------------------
# DNA damage / apoptosis module


def _build_dna_module() -> ModuleGraph:
    cells = (
        _cell("dna_top1_expression_z", "TOP1", "expression", gating=False,
              description="TOP1 expression proxy entering the TOP1 poison-complex node."),
        _cell("dna_top2a_expression_z", "TOP2A", "expression", gating=False,
              description="TOP2A expression proxy entering the TOP2 poison-complex node."),
        _cell("dna_slfn11_expression_z", "SLFN11", "expression", gating=False,
              description="SLFN11 expression proxy that modulates replication stress; never a p53 bypass edge."),
        _cell("dna_tp53_functional_state", "TP53", "functional_state", gating=True,
              description="Declared TP53 functional state; a gating input that cannot be mean-imputed."),
        _cell("dna_bax_bak_availability", "BAX", "expression", gating=False,
              description="BAX/BAK apoptotic-gate availability proxy; an optional non-gating modifier with a declared training reference."),
        _cell("dna_bcl2_expression_z", "BCL2", "expression", gating=False,
              description="BCL2 expression proxy entering the anti-apoptotic gate node."),
    )
    evidence = (
        _evidence("dna_damage_entry", "reactome_entry", "R-HSA-73894",
                  "DNA damage response entry", "design §3.1 DNA damage/apoptosis row; entry R-HSA-73894 is a locator only",
                  "DNA damage and checkpoint signalling are the declared upstream module boundary.", taxon=9606),
        _evidence("dna_apoptosis_entry", "reactome_entry", "R-HSA-109606",
                  "Intrinsic apoptosis entry", "design §3.1 DNA damage/apoptosis row; entry R-HSA-109606 is a locator only",
                  "Intrinsic apoptosis is the declared execution exit boundary.", taxon=9606),
        _evidence("dna_top1_poison_entry", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "TOP1 poison entry", "design §3.1 DNA damage row: TOP1/2 poison entries are separate",
                  "TOP1 poisoning leads to replication stress and DNA damage."),
        _evidence("dna_top2_poison_entry", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "TOP2 poison entry", "design §3.1 DNA damage row: TOP1 and TOP2 entries stay separate",
                  "TOP2 poisoning leads to DNA breaks and checkpoint signalling."),
        _evidence("dna_slfn11_replication_stress", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "SLFN11 and replication stress", "design §3.1 DNA damage row: no mandatory SLFN11->p53 edge",
                  "SLFN11 and replication stress jointly increase replication block; no SLFN11->p53 edge is declared."),
        _evidence("dna_repair_flux", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "Bounded merged repair flux", "design §3.1 DNA damage row: repair is a bounded merged flux",
                  "Repair is a bounded merged flux that removes residual damage."),
        _evidence("dna_atr_chk1", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "ATR/CHK1 checkpoint", "design §3.1 DNA damage row",
                  "Replication stress and damage engage the ATR/CHK1 checkpoint."),
        _evidence("dna_atm_chk2", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "ATM/CHK2 checkpoint", "design §3.1 DNA damage row",
                  "DNA breaks engage the ATM/CHK2 checkpoint."),
        _evidence("dna_p53_arrest", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "p53 stabilisation and p21 arrest", "design §3.1 DNA damage row: p53->p21 arrest",
                  "Checkpoint signalling stabilises p53, which induces p21-mediated arrest."),
        _evidence("dna_p53_apoptosis", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "p53 induces PUMA and the execution arm", "design §3.1 DNA damage row",
                  "p53 induces PUMA; PUMA activates BAX/BAK, MOMP, CASP9 and CASP3."),
        _evidence("dna_bcl2_gate", "structural_declaration",
                  "docs/design/stage-o-multi-module-pathways.md §3.1",
                  "BCL2 inhibits MOMP", "design §3.1 DNA damage row",
                  "BCL2 inhibits mitochondrial outer-membrane permeabilisation."),
    )
    nodes = (
        _node("TOP1_POISON", "TOP1 poison complex", "drug_target", "poison_complex_occupancy", "nucleus",
              "dimensionless", (_node_input_cell("dna_top1_expression_z", "modifier"),), "direct_state",
              ("TOP1",),
              "TOP1 poison-complex occupancy; drug perturbation acts as occupancy x available target, not as a catalytic inhibition.",
              target=True),
        _node("TOP2_POISON", "TOP2 poison complex", "drug_target", "poison_complex_occupancy", "nucleus",
              "dimensionless", (_node_input_cell("dna_top2a_expression_z", "modifier"),), "direct_state",
              ("TOP2A",),
              "TOP2 poison-complex occupancy; catalytic TOP inhibitors are not mapped here.",
              target=True),
        _node("REPLICATION_STRESS", "Replication stress", "signal", "replication_stress", "nucleus",
              "dimensionless",
              (
                  _node_input_node("TOP1_POISON", "activation"),
                  _node_input_cell("dna_slfn11_expression_z", "modifier"),
              ),
              "bounded_product", (),
              "Replication-stress gate; SLFN11 alone cannot create stress without a poison entry."),
        _node("DNA_DAMAGE", "DNA damage", "signal", "damage_signal", "nucleus", "fraction_of_pool",
              (
                  _node_input_node("TOP1_POISON", "production"),
                  _node_input_node("TOP2_POISON", "production"),
                  _node_input_node("REPAIR", "removal"),
              ),
              "production_removal_ratio", (),
              "Residual DNA-damage signal; production and bounded repair removal define the ratio."),
        _node("REPAIR", "Bounded repair flux", "signal", "repair_flux", "nucleus", "dimensionless",
              (_node_input_node("DNA_DAMAGE", "production"),), "linear_transcription", ("PARP1", "XRCC1", "RAD51"),
              "Bounded merged repair flux, capped by a declared design scale constant.",
              merge_rationale="DNA repair is merged into one bounded flux so no individual repair enzyme claims a fitted edge.",
              lost_information="Individual repair pathways and their kinetics are not distinguished; only the bounded net flux is modelled.",
              scale="dna_repair_flux_cap"),
        _node("ATR_CHK1", "ATR/CHK1 checkpoint", "checkpoint", "checkpoint_activity", "nucleus",
              "dimensionless",
              (
                  _node_input_node("REPLICATION_STRESS", "activation"),
                  _node_input_node("DNA_DAMAGE", "activation"),
              ),
              "threshold_gate", ("ATR", "CHEK1"),
              "ATR/CHK1 checkpoint; a fixed endpoint threshold converts drive into a checkpoint decision.",
              merge_rationale="ATR and CHK1 are merged into one checkpoint decision node.",
              lost_information="Checkpoint kinase kinetics and partial activation states are not distinguished.",
              threshold="dna_checkpoint_threshold"),
        _node("ATM_CHK2", "ATM/CHK2 checkpoint", "checkpoint", "checkpoint_activity", "nucleus",
              "dimensionless", (_node_input_node("DNA_DAMAGE", "activation"),), "threshold_gate",
              ("ATM", "CHEK2"),
              "ATM/CHK2 checkpoint; the same declared endpoint threshold decision as ATR/CHK1.",
              merge_rationale="ATM and CHK2 are merged into one checkpoint decision node.",
              lost_information="Checkpoint kinase kinetics and partial activation states are not distinguished.",
              threshold="dna_checkpoint_threshold"),
        _node("P53", "p53", "transcription_factor", "transcription_factor_activity", "nucleus",
              "dimensionless",
              (
                  _node_input_node("ATR_CHK1", "activation"),
                  _node_input_node("ATM_CHK2", "activation"),
                  _node_input_cell("dna_tp53_functional_state", "gate"),
              ),
              "gated_sum", ("TP53",),
              "Checkpoint-stabilised p53 gated by the declared TP53 functional state; p53-independent apoptosis is out of scope."),
        _node("P21", "p21", "transcription_factor", "transcript_level", "nucleus", "dimensionless",
              (_node_input_node("P53", "production"),), "linear_transcription", ("CDKN1A",),
              "p21 transcript arm of the arrest exit."),
        _node("PUMA", "PUMA", "signal", "transcript_level", "cytosol", "dimensionless",
              (_node_input_node("P53", "production"),), "linear_transcription", ("BBC3",),
              "PUMA transcript arm of the apoptotic exit."),
        _node("BAX_BAK", "BAX/BAK apoptotic gate", "effector", "apoptotic_gate", "mitochondrion",
              "dimensionless",
              (
                  _node_input_node("PUMA", "activation"),
                  _node_input_cell("dna_bax_bak_availability", "modifier"),
              ),
              "bounded_product", ("BAX", "BAK1"),
              "BAX/BAK activation requires PUMA and the declared apoptotic-gate availability proxy.",
              merge_rationale="BAX and BAK are merged into one apoptotic-gate effector.",
              lost_information="BAX/BAK isoform and oligomerisation states are not distinguished."),
        _node("MOMP", "MOMP", "signal", "permeabilization", "mitochondrion", "dimensionless",
              (
                  _node_input_node("BAX_BAK", "activation"),
                  _node_input_node("BCL2", "inhibition"),
              ),
              "opposing_drive", (),
              "Mitochondrial outer-membrane permeabilisation; BCL2 opposes the BAX/BAK drive."),
        _node("BCL2", "BCL2", "gate", "protein_availability", "mitochondrion", "dimensionless",
              (_node_input_cell("dna_bcl2_expression_z", "modifier"),), "direct_state", ("BCL2",),
              "Anti-apoptotic BCL2 gate; the declared BCL2 inhibitor target.",
              target=True),
        _node("CASP9", "CASP9", "effector", "caspase_activity", "cytosol", "dimensionless",
              (_node_input_node("MOMP", "activation"),), "opposing_drive", ("CASP9",),
              "Apoptosome-initiated caspase-9 activity."),
        _node("CASP3", "CASP3", "effector", "execution_activity", "cytosol", "dimensionless",
              (_node_input_node("CASP9", "activation"),), "threshold_gate", ("CASP3",),
              "Execution caspase gate; a fixed endpoint threshold converts caspase-9 drive into an execution decision.",
              threshold="dna_execution_threshold"),
    )
    edges = (
        _edge("TOP1_POISON_CAUSES_REPLICATION_STRESS", "TOP1_POISON", "REPLICATION_STRESS", "activation",
              "TOP1 poisoning stalls replication and creates replication stress.", "dna_slfn11_replication_stress"),
        _edge("TOP1_POISON_CAUSES_DAMAGE", "TOP1_POISON", "DNA_DAMAGE", "production",
              "TOP1 poisoning produces DNA damage.", "dna_top1_poison_entry"),
        _edge("TOP2_POISON_CAUSES_DAMAGE", "TOP2_POISON", "DNA_DAMAGE", "production",
              "TOP2 poisoning produces DNA breaks.", "dna_top2_poison_entry"),
        _edge("DAMAGE_INDUCES_REPAIR", "DNA_DAMAGE", "REPAIR", "production",
              "Residual damage induces the bounded repair flux.", "dna_repair_flux"),
        _edge("REPAIR_REMOVES_DAMAGE", "REPAIR", "DNA_DAMAGE", "removal",
              "Repair removes residual damage (negative feedback).", "dna_repair_flux",
              feedback=True, weight="dna_damage_clearance_gain"),
        _edge("REPLICATION_STRESS_ACTIVATES_ATR", "REPLICATION_STRESS", "ATR_CHK1", "activation",
              "Replication stress activates ATR/CHK1.", "dna_atr_chk1"),
        _edge("DAMAGE_ACTIVATES_ATR", "DNA_DAMAGE", "ATR_CHK1", "activation",
              "DNA damage also engages ATR/CHK1.", "dna_atr_chk1"),
        _edge("DAMAGE_ACTIVATES_ATM", "DNA_DAMAGE", "ATM_CHK2", "activation",
              "DNA breaks activate ATM/CHK2.", "dna_atm_chk2"),
        _edge("ATR_ACTIVATES_P53", "ATR_CHK1", "P53", "activation",
              "ATR/CHK1 checkpoint signalling stabilises p53.", "dna_p53_arrest"),
        _edge("ATM_ACTIVATES_P53", "ATM_CHK2", "P53", "activation",
              "ATM/CHK2 checkpoint signalling stabilises p53.", "dna_p53_apoptosis"),
        _edge("P53_INDUCES_P21", "P53", "P21", "transcriptional_induction",
              "p53 transcriptionally induces p21 and arrest.", "dna_p53_arrest"),
        _edge("P53_INDUCES_PUMA", "P53", "PUMA", "transcriptional_induction",
              "p53 transcriptionally induces PUMA and the apoptotic arm.", "dna_p53_apoptosis"),
        _edge("PUMA_ACTIVATES_BAX_BAK", "PUMA", "BAX_BAK", "activation",
              "PUMA activates BAX/BAK.", "dna_p53_apoptosis"),
        _edge("BAX_BAK_CAUSES_MOMP", "BAX_BAK", "MOMP", "activation",
              "BAX/BAK activation causes MOMP.", "dna_p53_apoptosis"),
        _edge("BCL2_INHIBITS_MOMP", "BCL2", "MOMP", "inhibition",
              "BCL2 inhibits MOMP.", "dna_bcl2_gate"),
        _edge("MOMP_ACTIVATES_CASP9", "MOMP", "CASP9", "activation",
              "MOMP activates caspase-9.", "dna_apoptosis_entry"),
        _edge("CASP9_ACTIVATES_CASP3", "CASP9", "CASP3", "activation",
              "Caspase-9 activates execution caspase-3.", "dna_apoptosis_entry"),
    )
    readouts = (
        ReadoutSpec(
            readout_id="dna_checkpoint_arrest",
            label="DNA-damage checkpoint arrest",
            role="arrest",
            nodes=("P21",),
            amplitude_parameter="readout_proliferation_amplitude",
            description="p21 transcript is the declared arrest exit of the DNA-damage module.",
            sign_convention="higher p21 activity increases the relative arrest drive",
        ),
        ReadoutSpec(
            readout_id="dna_apoptotic_execution",
            label="Apoptotic execution",
            role="death",
            nodes=("CASP3",),
            amplitude_parameter="readout_death_amplitude",
            description="CASP3 execution activity is the declared death exit of the DNA-damage module.",
            sign_convention="higher CASP3 activity increases the relative death propensity",
        ),
    )
    return ModuleGraph(
        schema=MODULE_GRAPH_SCHEMA,
        module_id="dna_damage_apoptosis_pathway",
        label="DNA damage/apoptosis module (TOP1/TOP2 poison, ATR/ATM checkpoints, p53 arrest and MOMP-CASP3 execution)",
        version=GRAPH_VERSION,
        nodes=nodes,
        edges=edges,
        evidence=evidence,
        cell_inputs=cells,
        readouts=readouts,
        context_gates=(),
        feedback_solutions=(
            FeedbackSolution(
                solution_id="dna_damage_repair_fixed_point",
                cycle_nodes=("DNA_DAMAGE", "REPAIR"),
                feedback_edges=("REPAIR_REMOVES_DAMAGE",),
                method="bounded_contraction_fixed_point",
                max_iterations=100,
                tolerance=1e-9,
            ),
        ),
        scope_exclusions=(
            "time_resolved_dynamics_not_modelled",
            "p53_independent_apoptosis_not_modelled",
            "other_cell_death_modes_not_modelled",
            "absolute_concentration_not_claimed",
        ),
    )


# ---------------------------------------------------------------------------
# Frozen module set and cross-module evidence/crosstalk registries


@dataclass(frozen=True)
class ModuleSet:
    """The four frozen module graphs plus the closed crosstalk registry."""

    schema: str
    version: str
    modules: tuple[ModuleGraph, ...]
    crosstalk_candidates: tuple[CrosstalkCandidate, ...]
    crosstalk_policy: CrosstalkPolicy
    scope: GraphScope
    set_evidence: tuple[EvidenceRecord, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != MODULE_SET_SCHEMA:
            _wrong("E-SCHEMA-001", "module_set/schema", MODULE_SET_SCHEMA, self.schema)
        _text(self.version, "module_set/version")
        if not isinstance(self.modules, tuple) or not self.modules:
            _wrong("E-SCHEMA-001", "module_set/modules", "a non-empty tuple", self.modules)
        module_ids = [module.module_id for module in self.modules]
        if len(set(module_ids)) != len(module_ids):
            _wrong("E-MAP-001", "module_set/modules", "unique module ids", module_ids)
        if tuple(module_ids) != MODULE_IDS:
            _wrong(
                "E-EVIDENCE-001",
                "module_set/modules",
                list(MODULE_IDS),
                list(module_ids),
                remedy="The four Stage O module graphs are frozen in the declared order.",
            )
        module_map = {module.module_id: module for module in self.modules}
        if not isinstance(self.set_evidence, tuple):
            _wrong(
                "E-SCHEMA-001",
                "module_set/set_evidence",
                "a tuple of set-level evidence records",
                type(self.set_evidence).__name__,
            )
        module_evidence_ids = {
            record.evidence_id for module in self.modules for record in module.evidence
        }
        set_evidence_ids: list[str] = []
        for record in self.set_evidence:
            if not isinstance(record, EvidenceRecord):
                _wrong("E-SCHEMA-001", "module_set/set_evidence", "EvidenceRecord instances", type(record).__name__)
            if record.evidence_id in module_evidence_ids:
                _wrong(
                    "E-MAP-001",
                    "module_set/set_evidence",
                    "set evidence ids disjoint from module evidence ids",
                    record.evidence_id,
                )
            set_evidence_ids.append(record.evidence_id)
        if len(set(set_evidence_ids)) != len(set_evidence_ids):
            _wrong("E-MAP-001", "module_set/set_evidence", "unique evidence ids", set_evidence_ids)
        if not isinstance(self.crosstalk_candidates, tuple):
            _wrong("E-SCHEMA-001", "module_set/crosstalk", "a tuple", type(self.crosstalk_candidates).__name__)
        if not isinstance(self.crosstalk_policy, CrosstalkPolicy):
            _wrong("E-SCHEMA-001", "module_set/crosstalk_policy", "a CrosstalkPolicy", type(self.crosstalk_policy).__name__)
        if not isinstance(self.scope, GraphScope):
            _wrong("E-SCHEMA-001", "module_set/scope", "a GraphScope", type(self.scope).__name__)
        candidate_ids = [candidate.candidate_id for candidate in self.crosstalk_candidates]
        if len(set(candidate_ids)) != len(candidate_ids):
            _wrong("E-MAP-001", "module_set/crosstalk", "unique candidate ids", candidate_ids)
        for candidate in self.crosstalk_candidates:
            if candidate.source_module not in module_map:
                _wrong("E-MAP-001", f"crosstalk/{candidate.candidate_id}", "a declared source module", candidate.source_module)
            if candidate.target_module not in module_map:
                _wrong("E-MAP-001", f"crosstalk/{candidate.candidate_id}", "a declared target module", candidate.target_module)
            source = module_map[candidate.source_module]
            target = module_map[candidate.target_module]
            if candidate.source_node not in source.node_map:
                _wrong("E-MAP-001", f"crosstalk/{candidate.candidate_id}", "a declared source node", candidate.source_node)
            if candidate.target_node not in target.node_map:
                _wrong("E-MAP-001", f"crosstalk/{candidate.candidate_id}", "a declared target node", candidate.target_node)
            if candidate.evidence_id not in self.evidence_map:
                _wrong("E-REF-001", f"crosstalk/{candidate.candidate_id}/evidence_id", "a declared evidence record", candidate.evidence_id)
            if candidate.enabled and self.crosstalk_policy.default_off:
                if not candidate.evidence_verified or not self.evidence_map[candidate.evidence_id].verified:
                    _wrong(
                        "E-EVIDENCE-001",
                        f"crosstalk/{candidate.candidate_id}/enabled",
                        False,
                        True,
                        remedy="An enabled candidate needs verified evidence; co-expression is never enough.",
                    )

    @property
    def module_map(self) -> Mapping[str, ModuleGraph]:
        return MappingProxyType({module.module_id: module for module in self.modules})

    @property
    def evidence_records(self) -> tuple[EvidenceRecord, ...]:
        records: list[EvidenceRecord] = []
        seen: dict[str, EvidenceRecord] = {}
        for record in (*self.set_evidence, *(item for module in self.modules for item in module.evidence)):
            if record.evidence_id in seen:
                if seen[record.evidence_id] != record:
                    _wrong(
                        "E-EVIDENCE-001",
                        f"evidence/{record.evidence_id}",
                        "one record per evidence id",
                        "conflicting duplicate records",
                    )
                continue
            seen[record.evidence_id] = record
            records.append(record)
        for candidate in self.crosstalk_candidates:
            if candidate.evidence_id not in seen:
                _wrong(
                    "E-REF-001",
                    f"crosstalk/{candidate.candidate_id}/evidence_id",
                    "a declared evidence record",
                    candidate.evidence_id,
                )
        return tuple(records)

    @property
    def evidence_map(self) -> Mapping[str, EvidenceRecord]:
        return MappingProxyType({record.evidence_id: record for record in self.evidence_records})

    @property
    def enabled_crosstalk(self) -> tuple[CrosstalkCandidate, ...]:
        return tuple(candidate for candidate in self.crosstalk_candidates if candidate.enabled)

    @property
    def closed_crosstalk(self) -> tuple[CrosstalkCandidate, ...]:
        return tuple(candidate for candidate in self.crosstalk_candidates if not candidate.enabled)

    @property
    def graph_hash(self) -> str:
        return stable_digest(
            {
                "modules": [
                    {"module_id": module.module_id, "graph_hash": module.graph_hash}
                    for module in self.modules
                ],
                "crosstalk": [candidate.to_dict() for candidate in self.crosstalk_candidates],
            }
        )

    @property
    def evidence_hash(self) -> str:
        return stable_digest(
            {"records": [record.to_dict() for record in self.evidence_records]}
        )

    @property
    def node_count(self) -> int:
        return sum(len(module.nodes) for module in self.modules)

    @property
    def edge_count(self) -> int:
        return sum(len(module.edges) for module in self.modules)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "version": self.version,
            "scope": self.scope.to_dict(),
            "crosstalk_policy": self.crosstalk_policy.to_dict(),
            "modules": [module.to_dict() for module in self.modules],
            "set_evidence": [record.to_dict() for record in self.set_evidence],
            "evidence": [record.to_dict() for record in self.evidence_records],
            "crosstalk_candidates": [candidate.to_dict() for candidate in self.crosstalk_candidates],
            "graph_hash": self.graph_hash,
            "evidence_hash": self.evidence_hash,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


@dataclass(frozen=True)
class ModuleSetAudit:
    """Audit of the whole frozen set, including the closed crosstalk registry."""

    module_id: str = "module_set"
    graph_hash: str = ""
    evidence_hash: str = ""
    module_audits: tuple[ModuleAudit, ...] = ()
    findings: tuple[AuditFinding, ...] = ()
    closed_crosstalk_ids: tuple[str, ...] = ()
    enabled_crosstalk_ids: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.findings and all(audit.ok for audit in self.module_audits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_id": self.module_id,
            "graph_hash": self.graph_hash,
            "evidence_hash": self.evidence_hash,
            "module_audits": [audit.to_dict() for audit in self.module_audits],
            "findings": [finding.to_dict() for finding in self.findings],
            "closed_crosstalk_ids": list(self.closed_crosstalk_ids),
            "enabled_crosstalk_ids": list(self.enabled_crosstalk_ids),
        }


def audit_module_set(module_set: ModuleSet) -> ModuleSetAudit:
    """Audit each module and the cross-module crosstalk closure."""

    audits = tuple(audit_module(module) for module in module_set.modules)
    findings: list[AuditFinding] = []
    for candidate in module_set.crosstalk_candidates:
        if candidate.enabled:
            evidence = module_set.evidence_map[candidate.evidence_id]
            if not candidate.evidence_verified or not evidence.verified:
                findings.append(
                    AuditFinding(
                        code="E-EVIDENCE-001",
                        module_id="module_set",
                        object_ref=candidate.candidate_id,
                        message="crosstalk candidate is enabled without verified evidence",
                    )
                )
        if not candidate.enabled and not module_set.crosstalk_policy.default_off:
            findings.append(
                AuditFinding(
                    code="E-EVIDENCE-001",
                    module_id="module_set",
                    object_ref=candidate.candidate_id,
                    message="crosstalk candidate is closed while the policy does not freeze it closed",
                )
            )
    return ModuleSetAudit(
        module_id="module_set",
        graph_hash=module_set.graph_hash,
        evidence_hash=module_set.evidence_hash,
        module_audits=audits,
        findings=tuple(findings),
        closed_crosstalk_ids=tuple(candidate.candidate_id for candidate in module_set.closed_crosstalk),
        enabled_crosstalk_ids=tuple(candidate.candidate_id for candidate in module_set.enabled_crosstalk),
    )


# ---------------------------------------------------------------------------
# Declared perturbation rules (design §3.2): no black-box perturbation function


def drug_occupancy(
    dose_uM: float,
    *,
    log_potency_uM: float,
    hill_exponent: float = 1.0,
) -> float:
    """Occupancy ``q(d) = d^h / (K^h + d^h)`` with ``K = 10^log10(K)``.

    ``d`` and ``K`` are micro-molar; ``h=1`` is the declared first-version
    convention.  ``q(0) = 0`` by construction, so the vehicle and zero dose
    share the reference state.  Non-positive doses below the floating point
    threshold return exactly zero and never a numerical residue.
    """

    dose = _number(dose_uM, "drug_occupancy/dose_uM")
    if dose < 0.0:
        _wrong("E-NUM-001", "drug_occupancy/dose_uM", "a non-negative dose in uM", dose)
    log_potency = _number(log_potency_uM, "drug_occupancy/log_potency_uM")
    exponent = _number(hill_exponent, "drug_occupancy/hill_exponent")
    if exponent <= 0.0:
        _wrong("E-NUM-001", "drug_occupancy/hill_exponent", "a positive Hill exponent", exponent)
    if dose == 0.0:
        return 0.0
    potency = 10.0 ** log_potency
    numerator = dose**exponent
    denominator = potency**exponent + numerator
    if denominator == 0.0:  # pragma: no cover - guarded by finite positive inputs
        return 0.0
    occupancy = numerator / denominator
    return min(max(occupancy, 0.0), 1.0)


def apply_inhibitory_perturbation(node_activity: float, occupancy: float) -> float:
    """Inhibition perturbs a node as ``activity * (1 - q)`` (identity at q=0)."""

    activity = _unit_interval(node_activity, "perturbation/node_activity")
    fraction = _unit_interval(occupancy, "perturbation/occupancy")
    return activity * (1.0 - fraction)


def apply_poison_perturbation(target_available: float, occupancy: float) -> float:
    """TOP-poison entry is ``target_available * q`` (zero damage at q=0)."""

    available = _unit_interval(target_available, "perturbation/target_available")
    fraction = _unit_interval(occupancy, "perturbation/occupancy")
    return available * fraction


def edge_contribution(edge: EdgeSpec, source_activity: float, *, weight: float = 1.0) -> float:
    """Declared edge transfer: ``sign * weight * source_activity``.

    An inactivated source node (activity 0) contributes exactly zero, so it
    cannot transmit a signal; a negative weight is rejected because the edge
    direction is frozen.
    """

    if not isinstance(edge, EdgeSpec):
        _wrong("E-SCHEMA-001", "edge_contribution/edge", "an EdgeSpec", type(edge).__name__)
    activity = _unit_interval(source_activity, "edge_contribution/source_activity")
    gain = _number(weight, "edge_contribution/weight")
    if gain < 0.0:
        _wrong(
            "E-EVIDENCE-001",
            "edge_contribution/weight",
            "a non-negative fixed weight",
            gain,
            remedy="Edge direction is fixed by the declared sign; weights never flip it.",
        )
    return edge.sign * gain * activity


# ---------------------------------------------------------------------------
# Frozen declarations

ERK_MODULE = _build_erk_module()
PI3K_MODULE = _build_pi3k_module()
CDK_MODULE = _build_cdk_module()
DNA_MODULE = _build_dna_module()
MODULES: tuple[ModuleGraph, ...] = (ERK_MODULE, PI3K_MODULE, CDK_MODULE, DNA_MODULE)

CROSSTALK_CANDIDATES: tuple[CrosstalkCandidate, ...] = (
    CrosstalkCandidate(
        candidate_id="erk_to_cyclin_d",
        source_module=ERK_MODULE.module_id,
        target_module=CDK_MODULE.module_id,
        source_node="ERK",
        target_node="CYCLIN_D",
        sign=1,
        mechanism="ERK signalling can induce Cyclin D in some tissue contexts.",
        evidence_id="erk_cyclin_d_crosstalk",
        context="tissue_context_required",
        evidence_verified=False,
        enabled=False,
    ),
)

_CROSSTALK_EVIDENCE = (
    _evidence(
        "erk_cyclin_d_crosstalk",
        "structural_declaration",
        "docs/design/stage-o-multi-module-pathways.md §3.3",
        "ERK to Cyclin D crosstalk candidate",
        "design §3.3: crosstalk candidates stay closed until evidence and a pre-registered on/off comparison exist",
        "A cross-module ERK->Cyclin D edge is declared as a closed candidate only; co-expression or a fitting gain is never enough.",
    ),
)


def _build_module_set() -> ModuleSet:
    # Cross-module evidence is set-level: the frozen ERK module is reused
    # verbatim and a new module never mutates its evidence or graph hash.
    return ModuleSet(
        schema=MODULE_SET_SCHEMA,
        version=GRAPH_VERSION,
        modules=MODULES,
        crosstalk_candidates=CROSSTALK_CANDIDATES,
        crosstalk_policy=CrosstalkPolicy(),
        scope=GraphScope(),
        set_evidence=_CROSSTALK_EVIDENCE,
    )


MODULE_SET = _build_module_set()
MODULE_MAP: Mapping[str, ModuleGraph] = MODULE_SET.module_map
EVIDENCE_RECORDS: tuple[EvidenceRecord, ...] = MODULE_SET.evidence_records
EVIDENCE_MAP: Mapping[str, EvidenceRecord] = MODULE_SET.evidence_map
MODULE_NODE_IDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {module.module_id: module.node_ids for module in MODULE_SET.modules}
)
MODULE_EDGE_IDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {module.module_id: module.edge_ids for module in MODULE_SET.modules}
)
MODULE_READOUT_IDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        module.module_id: tuple(readout.readout_id for readout in module.readouts)
        for module in MODULE_SET.modules
    }
)

#: The Stage N-1 ERK parity is asserted at import time: a drift in either module
#: is a schema failure rather than a silent divergence.
if tuple(
    (edge.edge_id, edge.source, edge.target, edge.sign, edge.mechanism_class, edge.is_feedback)
    for edge in ERK_MODULE.edges
) != stage_n.ERK_EDGE_SPECIFICATIONS:
    _wrong(
        "E-EVIDENCE-001",
        "erk_module/edges",
        [list(spec) for spec in stage_n.ERK_EDGE_SPECIFICATIONS],
        [
            [edge.edge_id, edge.source, edge.target, edge.sign, edge.mechanism_class, edge.is_feedback]
            for edge in ERK_MODULE.edges
        ],
        remedy="The ERK module must preserve the frozen Stage N-1 six nodes and edges.",
    )
if ERK_MODULE.node_ids != stage_n.NODE_IDS:
    _wrong(
        "E-EVIDENCE-001",
        "erk_module/nodes",
        list(stage_n.NODE_IDS),
        list(ERK_MODULE.node_ids),
        remedy="The ERK module must preserve the frozen Stage N-1 node set.",
    )


__all__ = [
    "MODULE_GRAPH_SCHEMA",
    "MODULE_SET_SCHEMA",
    "CROSSTALK_SCHEMA",
    "GRAPH_VERSION",
    "MODULE_IDS",
    "COMPARTMENTS",
    "NODE_UNITS",
    "NODE_ROLES",
    "MOLECULAR_STATES",
    "READOUT_ROLES",
    "FEATURE_KINDS",
    "EDGE_MECHANISMS",
    "CONTEXTS",
    "EVIDENCE_KINDS",
    "UNRESOLVED_RELEASE",
    "UPDATE_RULES",
    "UPDATE_RULE_MAP",
    "NodeInput",
    "CellInputRequirement",
    "EvidenceRecord",
    "UpdateRule",
    "evaluate_update_rule",
    "NodeSpec",
    "EdgeSpec",
    "ReadoutSpec",
    "ContextGate",
    "FeedbackSolution",
    "ModuleGraph",
    "CrosstalkCandidate",
    "CrosstalkPolicy",
    "GraphScope",
    "AuditFinding",
    "ModuleAudit",
    "audit_module",
    "ModuleSet",
    "ModuleSetAudit",
    "audit_module_set",
    "ERK_MODULE",
    "PI3K_MODULE",
    "CDK_MODULE",
    "DNA_MODULE",
    "MODULES",
    "MODULE_SET",
    "MODULE_MAP",
    "EVIDENCE_RECORDS",
    "EVIDENCE_MAP",
    "MODULE_NODE_IDS",
    "MODULE_EDGE_IDS",
    "MODULE_READOUT_IDS",
    "CROSSTALK_CANDIDATES",
    "drug_occupancy",
    "apply_inhibitory_perturbation",
    "apply_poison_perturbation",
    "edge_contribution",
]
