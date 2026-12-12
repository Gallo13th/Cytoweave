"""Stage O-2 parameter registry, cell-line input mapping, drug adjudication,
completeness gate, freeze bundle and the frozen self-authored fixture.

Design authority: ``docs/design/stage-o-multi-module-pathways.md`` §3.2
(parameter ownership, cell-line inputs, drug MOA/target adjudication,
``UNADJUDICATED`` semantics and the no-black-box flag), §3.3 (completeness
gate and crosstalk closure), §4 (endpoint amplitudes and thresholds) and §6
(the O-2 work package).

What this module freezes
------------------------
* **Parameter registry** with the design's ``fixed|fit|derived`` status, unit,
  interval/bounds, owner and source for every parameter.  The only ``fit``
  parameters are the declared per-module net gains (DUSP6 feedback, PTEN
  consumption, RB phosphorylation, damage clearance), the two shared endpoint
  amplitudes and one effective ``log10(K/uM)`` per adjudicated drug.  Every
  ``fixed`` value is labelled as a pre-registered scale convention, never as a
  literature measurement.  A ``literature_value`` source requires a verified
  citation; no citation is fabricated.  A ``derived`` parameter declares its
  formula and its declared dependencies (the drug potency ``K = 10^logK``).
* **Cell-line input mapping** from every module-declared molecular-state input
  to a declared measurement family and frozen bounded transform.  Gating
  RB1/PTEN/TP53 functional states are ``refuse``-on-missing and can never be
  mean-imputed; optional expression/hotspot proxies declare their imputation
  reference.
* **Drug MOA/target adjudication** with the closed ``UNADJUDICATED`` result:
  a drug class is only admitted from an exact declared MOA token, the target
  genes must stay inside the declared class, isoform-selective classes refuse
  pan-family annotations, multi-target annotations are refused unless every
  path is closed, dose intervals outside the declared window are refused, and
  the monomer-selective RAF dimer paradox stays at the mapping gate.  A
  ``UNADJUDICATED`` drug yields a topology-only audit and no sensitivity value.
* **Completeness gate**: for every admitted drug it checks target -> readout
  reachability, active-path closure, declared parameter/evidence/cell-input
  traceability, the gating-input availability of the supplied cell profile, the
  zero-dose/vehicle identity, the inhibition/poison perturbation placement and
  the frozen ``graph_hash + evidence_hash + parameter_mask + mapping_hash +
  split_hash`` bundle.  Failures return a reason code, never a number.
* **Closed crosstalk** is inherited from :mod:`cytoweave.stage_o_graph`: the
  candidate table defaults off and no candidate may be opened without verified
  evidence.

The committed fixture ``tests/fixtures/stage_o_graph`` is entirely
self-authored deterministic CC0 data: no DepMap, PRISM or Reactome bytes are
included, the Reactome identifiers are the design's entry pointers (declared
evidence locators, not a resolved Stage L snapshot claim), the cell lines and
drugs are synthetic ``ACH-9xxxxx`` / ``SYN-...`` identifiers, and no network
module is imported.  ``load_fixture`` verifies the manifest digests, the
declared counts and the declared projection bytes; it never re-estimates a
scale, never fills a gating input and never fits anything.

Fixed public API: :data:`PARAMETER_REGISTRY`, :data:`INPUT_MAPPINGS`,
:data:`FIXTURE_PROFILES`, :data:`DRUG_TABLE`, :func:`adjudicate`,
:func:`audit_drug`, :func:`evaluate_gate`, :func:`freeze_bundle`,
:func:`verify_freeze`, :func:`load_fixture`, :func:`write_synthetic_fixture`
and the frozen dataclasses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
import re
from typing import Any

from .errors import contract_fail
from .specs import stable_digest
from . import stage_o_graph as graph


# ---------------------------------------------------------------------------
# Schema identity and declared vocabulary

PARAMETER_REGISTRY_SCHEMA = "cytoweave.stage_o.parameter_registry/v1"
CELL_INPUT_MAPPING_SCHEMA = "cytoweave.stage_o.cell_input_mapping/v1"
DRUG_MAPPING_SCHEMA = "cytoweave.stage_o.drug_mapping/v1"
FREEZE_SCHEMA = "cytoweave.stage_o.freeze_bundle/v1"
COMPLETENESS_SCHEMA = "cytoweave.stage_o.completeness_report/v1"
FIXTURE_SCHEMA = "cytoweave.stage_o.graph_fixture/v1"
SNAPSHOT_SCHEMA = "cytoweave.stage_o.graph_snapshot/v1"
REGISTRY_VERSION = "1.0.0"

PARAMETER_STATUSES = ("fixed", "fit", "derived")
PARAMETER_ROLES = frozenset(
    {
        "node_reference",
        "node_pool",
        "node_capacity",
        "edge_weight",
        "module_net_gain",
        "readout_amplitude",
        "readout_threshold",
        "drug_log_potency",
        "drug_potency",
        "drug_hill_exponent",
    }
)
PARAMETER_UNITS = frozenset({"dimensionless", "fraction_of_pool", "log10(uM)", "uM"})
ROLE_UNITS: Mapping[str, str] = MappingProxyType(
    {
        "node_reference": "dimensionless",
        "node_pool": "fraction_of_pool",
        "node_capacity": "dimensionless",
        "edge_weight": "dimensionless",
        "module_net_gain": "dimensionless",
        "readout_amplitude": "dimensionless",
        "readout_threshold": "dimensionless",
        "drug_log_potency": "log10(uM)",
        "drug_potency": "uM",
        "drug_hill_exponent": "dimensionless",
    }
)
SOURCE_KINDS = frozenset(
    {
        "preregistered_scale_convention",
        "fit_specification",
        "derived_definition",
        "literature_value",
        "measured_value",
        "training_estimate",
    }
)
STATUS_SOURCE_KINDS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "fixed": frozenset(
            {"preregistered_scale_convention", "literature_value", "measured_value"}
        ),
        "fit": frozenset({"fit_specification", "training_estimate"}),
        "derived": frozenset({"derived_definition"}),
    }
)

FEATURE_TRANSFORMS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "hotspot": frozenset({"hotspot_bool"}),
        "expression": frozenset({"zscore_bounded_sigmoid"}),
        "functional_state": frozenset({"functional_state_bool"}),
    }
)
DATASET_COLUMNS: Mapping[str, str] = MappingProxyType(
    {
        "hotspot": "CCLE_mutations",
        "expression": "CCLE_expression",
        "functional_state": "derived_functional_state",
    }
)
MISSING_POLICIES = frozenset(
    {"refuse", "impute_training_median", "absence_means_not_mutated"}
)
DEFAULT_REFERENCE_VALUES: Mapping[str, float | None] = MappingProxyType(
    {"hotspot": 0.0, "expression": 0.5, "functional_state": None}
)
DEFAULT_TRANSFORMS: Mapping[str, str] = MappingProxyType(
    {
        "hotspot": "hotspot_bool",
        "expression": "zscore_bounded_sigmoid",
        "functional_state": "functional_state_bool",
    }
)

SELECTIVITIES = frozenset({"isoform_selective", "pan_family", "multi_target"})
DRUG_ACTIONS = frozenset({"inhibition", "poison", "activation"})
ADJUDICATION_STATUSES = frozenset({"ADJUDICATED", "UNADJUDICATED"})
ADMISSION_STATUSES = frozenset({"ADMITTED", "UNADJUDICATED", "REFUSED"})

#: Declared admissible dose window of the first version (uM, lower exclusive).
ADMISSIBLE_DOSE_INTERVAL_UM = (0.0, 100.0)

UNADJUDICATED_REASONS = frozenset(
    {
        "moa_not_declared",
        "action_not_declared",
        "action_sign_conflict",
        "target_annotation_missing",
        "target_class_conflict",
        "selectivity_not_declared",
        "pan_family_out_of_scope",
        "multi_target_unclosed_paths",
        "dose_interval_missing",
        "dose_interval_out_of_range",
        "raf_dimer_mechanism_missing",
        "evidence_missing",
    }
)

REFUSAL_REASONS = frozenset(
    {
        "unknown_module",
        "unknown_target_node",
        "module_graph_invalid",
        "target_not_drug_eligible",
        "target_unreachable_readout",
        "unknown_parameter",
        "parameter_status_invalid",
        "missing_parameter_bounds",
        "missing_cell_input_mapping",
        "missing_gating_input",
        "black_box_forbidden",
        "action_sign_conflict",
        "freeze_mismatch",
        "missing_verified_evidence",
        "zero_dose_not_vehicle_consistent",
    }
)

STATUS_REASON_CODES = frozenset(
    {
        "UNADJUDICATED": UNADJUDICATED_REASONS,
        "REFUSED": REFUSAL_REASONS,
    }
)

DRUG_CLASS_IDS = (
    "raf_inhibitor",
    "mek_inhibitor",
    "pi3k_alpha_inhibitor",
    "cdk4_6_inhibitor",
    "top1_poison",
    "top2_poison",
    "bcl2_inhibitor",
)

#: Exact MOA tokens admitted by the first-version drug table.  A near-token
#: ("BRAF inhibitor", "mTOR inhibitor", "topoisomerase catalytic inhibitor")
#: is never silently treated as a declared class.
MOA_TOKENS: Mapping[str, str] = MappingProxyType(
    {
        "raf inhibitor": "raf_inhibitor",
        "mek inhibitor": "mek_inhibitor",
        "pi3k alpha inhibitor": "pi3k_alpha_inhibitor",
        "cdk4/6 inhibitor": "cdk4_6_inhibitor",
        "top1 poison": "top1_poison",
        "top2 poison": "top2_poison",
        "bcl2 inhibitor": "bcl2_inhibitor",
    }
)

FORBIDDEN_CLAIMS = frozenset(
    {
        "black_box_prediction",
        "forced_target_mapping",
        "absolute_potency",
        "clinical_benefit",
        "time_resolved_dynamics",
    }
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "stage_o_graph"


# ---------------------------------------------------------------------------
# Strict-schema helpers

_IDENTIFIER = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,63}$")
_LOWER_ID = re.compile(r"^[a-z][a-z0-9_]*$")
_NODE_ID = re.compile(r"^[A-Z][A-Z0-9_]*$")
_GENE = re.compile(r"^[A-Z][A-Z0-9-]{0,15}$")
_CANONICAL_DRUG = re.compile(r"^SYN-[A-Z0-9]+(?:-[A-Z0-9]+)*$")
_BROAD_ID = re.compile(r"^BRD-K[0-9]{7}$")
_CELL_LINE_ID = re.compile(r"^ACH-[0-9]{6}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_PMID = re.compile(r"^PMID:[1-9][0-9]{6,8}$")
_DOI = re.compile(r"^DOI:10\.[0-9]{4,9}/\S+$")
_OWNER = re.compile(r"^[a-z_]+:[A-Za-z0-9_.:-]+$")

_FAIL = partial(contract_fail, stage="schema", object_ref=("stage_o_registry",))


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
        _wrong("E-NUM-001", path, "a value in [0, 1]", value)
    return number


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _wrong("E-SCHEMA-001", path, "an integer", value)
    if value < minimum:
        _wrong("E-SCHEMA-001", path, f"an integer >= {minimum}", value)
    return value


def _sequence_of_text(
    values: Any,
    path: str,
    *,
    minimum: int = 0,
    pattern: re.Pattern[str] | None = None,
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


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _contexts(values: Any, path: str) -> tuple[str, ...]:
    _sequence_of_text(values, path, minimum=1)
    for value in values:
        if value not in graph.CONTEXTS:
            _wrong("E-CONTEXT-001", path, sorted(graph.CONTEXTS), value)
    return values


# ---------------------------------------------------------------------------
# Parameter source, spec and registry


@dataclass(frozen=True)
class ParameterSource:
    """Where a declared parameter comes from (design §3.2 source classes)."""

    kind: str
    reference: str
    verified: bool = False
    citation: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in SOURCE_KINDS:
            _wrong("E-SCHEMA-001", "source/kind", sorted(SOURCE_KINDS), self.kind)
        _text(self.reference, "source/reference")
        _boolean(self.verified, "source/verified")
        if self.citation is not None:
            if not (_PMID.fullmatch(self.citation) or _DOI.fullmatch(self.citation)):
                _wrong(
                    "E-SCHEMA-001",
                    "source/citation",
                    "a PMID:... or DOI:10.... citation",
                    self.citation,
                )
            if self.kind != "literature_value":
                _wrong(
                    "E-EVIDENCE-001",
                    "source/kind",
                    "literature_value",
                    self.kind,
                    remedy="Only a literature value may carry a citation.",
                )
            if not self.verified:
                _wrong(
                    "E-EVIDENCE-001",
                    "source/verified",
                    True,
                    self.verified,
                    remedy="A citation is admitted only with verified=True.",
                )
        if self.kind == "literature_value" and self.citation is None:
            _wrong("E-EVIDENCE-001", "source/citation", "a verified citation", None)
        if self.kind != "literature_value" and (self.citation is not None or self.verified):
            _wrong(
                "E-EVIDENCE-001",
                "source",
                "no citation and no verified flag for a non-literature source",
                {"citation": self.citation, "verified": self.verified},
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "reference": self.reference,
            "verified": self.verified,
            "citation": self.citation,
        }


@dataclass(frozen=True)
class ParameterSpec:
    """One declared parameter: status, unit, interval, owner and source.

    ``fixed`` carries a declared design value, ``fit`` is an unknown effective
    quantity with declared bounds and no default, and ``derived`` declares a
    deterministic formula over other declared parameters.
    """

    parameter_id: str
    module_id: str
    owner: str
    unit: str
    role: str
    status: str
    source: ParameterSource
    applicable_context: tuple[str, ...]
    bounds: tuple[float, float] | None = None
    value: float | None = None
    expression: str = ""
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _text(self.parameter_id, "parameter/parameter_id", pattern=_LOWER_ID)
        _text(self.module_id, "parameter/module_id", pattern=_IDENTIFIER)
        _text(self.owner, "parameter/owner")
        if self.unit not in PARAMETER_UNITS:
            _wrong("E-UNIT-001", "parameter/unit", sorted(PARAMETER_UNITS), self.unit)
        if self.role not in PARAMETER_ROLES:
            _wrong("E-SCHEMA-001", "parameter/role", sorted(PARAMETER_ROLES), self.role)
        expected_unit = ROLE_UNITS[self.role]
        if self.unit != expected_unit:
            _wrong(
                "E-UNIT-001",
                "parameter/unit",
                expected_unit,
                self.unit,
                remedy=f"Role {self.role!r} fixes the declared unit.",
            )
        if self.status not in PARAMETER_STATUSES:
            _wrong("E-SCHEMA-001", "parameter/status", list(PARAMETER_STATUSES), self.status)
        if not isinstance(self.source, ParameterSource):
            _wrong("E-SCHEMA-001", "parameter/source", "a ParameterSource", type(self.source).__name__)
        if self.source.kind not in STATUS_SOURCE_KINDS[self.status]:
            _wrong(
                "E-EVIDENCE-001",
                "parameter/source/kind",
                sorted(STATUS_SOURCE_KINDS[self.status]),
                self.source.kind,
                remedy="A fixed value is a declared scale/literature/measured value; a fit value has no default.",
            )
        if not self.applicable_context:
            _wrong("E-CONTEXT-001", "parameter/applicable_context", "a non-empty context tuple", self.applicable_context)
        for context in self.applicable_context:
            if context not in graph.CONTEXTS:
                _wrong("E-CONTEXT-001", "parameter/applicable_context", sorted(graph.CONTEXTS), context)
        if self.status == "fixed":
            if self.value is None:
                _wrong("E-SCHEMA-001", "parameter/value", "a declared value for a fixed parameter", None)
            declared = _number(self.value, "parameter/value")
            if self.bounds is not None:
                lower, upper = self._validated_bounds()
                if not lower <= declared <= upper:
                    _wrong("E-NUM-001", "parameter/value", f"a value within {self.bounds}", declared)
            if self.expression or self.depends_on:
                _wrong("E-SCHEMA-001", "parameter/expression", "empty for a fixed parameter", self.expression)
        elif self.status == "fit":
            if self.value is not None:
                _wrong(
                    "E-SCHEMA-001",
                    "parameter/value",
                    "no default for a fit parameter",
                    self.value,
                    remedy="Fit parameters are estimated by O-3; a default would be a fabrication.",
                )
            if self.bounds is None:
                _wrong("E-SCHEMA-001", "parameter/bounds", "declared fit bounds", None)
            self._validated_bounds()
            if self.expression or self.depends_on:
                _wrong("E-SCHEMA-001", "parameter/expression", "empty for a fit parameter", self.expression)
        else:  # derived
            if self.value is not None:
                _wrong("E-SCHEMA-001", "parameter/value", "no value for a derived parameter", self.value)
            if self.bounds is not None:
                _wrong("E-SCHEMA-001", "parameter/bounds", "no bounds for a derived parameter", self.bounds)
            _text(self.expression, "parameter/expression", expected="a declared derivation formula")
            _sequence_of_text(self.depends_on, "parameter/depends_on", minimum=1, pattern=_LOWER_ID)
            if self.parameter_id in self.depends_on:
                _wrong("E-MAP-001", "parameter/depends_on", "dependencies other than self", self.parameter_id)

    def _validated_bounds(self) -> tuple[float, float]:
        if not isinstance(self.bounds, tuple) or len(self.bounds) != 2:
            _wrong("E-SCHEMA-001", "parameter/bounds", "(lower, upper)", self.bounds)
        lower = _number(self.bounds[0], "parameter/bounds/lower")
        upper = _number(self.bounds[1], "parameter/bounds/upper")
        if not lower < upper:
            _wrong("E-SCHEMA-001", "parameter/bounds", "lower < upper", (lower, upper))
        object.__setattr__(self, "bounds", (lower, upper))
        return lower, upper

    @property
    def is_fixed(self) -> bool:
        return self.status == "fixed"

    @property
    def is_fit(self) -> bool:
        return self.status == "fit"

    @property
    def is_derived(self) -> bool:
        return self.status == "derived"

    def _hash_payload(self) -> dict[str, Any]:
        return {
            "parameter_id": self.parameter_id,
            "module_id": self.module_id,
            "owner": self.owner,
            "unit": self.unit,
            "role": self.role,
            "status": self.status,
            "source": self.source.to_dict(),
            "applicable_context": list(self.applicable_context),
            "bounds": None if self.bounds is None else list(self.bounds),
            "value": self.value,
            "expression": self.expression,
            "depends_on": list(self.depends_on),
        }

    @property
    def freeze_hash(self) -> str:
        return stable_digest(self._hash_payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._hash_payload()
        payload["freeze_hash"] = self.freeze_hash
        return payload


@dataclass(frozen=True)
class ParameterRegistry:
    """Frozen, ordered parameter registry with fixed/fit/derived masks."""

    schema: str
    version: str
    parameters: tuple[ParameterSpec, ...]

    def __post_init__(self) -> None:
        if self.schema != PARAMETER_REGISTRY_SCHEMA:
            _wrong("E-SCHEMA-001", "registry/schema", PARAMETER_REGISTRY_SCHEMA, self.schema)
        _text(self.version, "registry/version")
        if not isinstance(self.parameters, tuple) or not self.parameters:
            _wrong("E-SCHEMA-001", "registry/parameters", "a non-empty tuple", self.parameters)
        ids = [spec.parameter_id for spec in self.parameters]
        if len(set(ids)) != len(ids):
            _wrong("E-MAP-001", "registry/parameters", "unique parameter ids", ids)
        known = set(ids)
        for spec in self.parameters:
            if not isinstance(spec, ParameterSpec):
                _wrong("E-SCHEMA-001", "registry/parameters", "ParameterSpec instances", type(spec).__name__)
            if spec.module_id not in {"module_set", *graph.MODULE_IDS}:
                _wrong(
                    "E-MAP-001",
                    f"registry/{spec.parameter_id}/module_id",
                    ["module_set", *graph.MODULE_IDS],
                    spec.module_id,
                )
            for dependency in spec.depends_on:
                if dependency not in known:
                    _wrong(
                        "E-REF-001",
                        f"registry/{spec.parameter_id}/depends_on",
                        "a declared parameter",
                        dependency,
                        remedy="A derived parameter may only reference declared parameters.",
                    )
        for status in PARAMETER_STATUSES:
            if not any(spec.status == status for spec in self.parameters):
                _wrong("E-SCHEMA-001", "registry/parameters", f"at least one {status} parameter", 0)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(spec.parameter_id for spec in self.parameters)

    @property
    def fit_parameters(self) -> tuple[ParameterSpec, ...]:
        return tuple(spec for spec in self.parameters if spec.is_fit)

    @property
    def fixed_parameters(self) -> tuple[ParameterSpec, ...]:
        return tuple(spec for spec in self.parameters if spec.is_fixed)

    @property
    def derived_parameters(self) -> tuple[ParameterSpec, ...]:
        return tuple(spec for spec in self.parameters if spec.is_derived)

    @property
    def parameter_mask(self) -> Mapping[str, str]:
        return MappingProxyType({spec.parameter_id: spec.status for spec in self.parameters})

    @property
    def mask_hash(self) -> str:
        return stable_digest(
            {"parameter_mask": [[spec.parameter_id, spec.status] for spec in self.parameters]}
        )

    @property
    def unknown_parameter_count(self) -> int:
        return len(self.fit_parameters)

    @property
    def frozen_parameter_count(self) -> int:
        return len(self.fixed_parameters) + len(self.derived_parameters)

    def by_name(self, parameter_id: str) -> ParameterSpec:
        for spec in self.parameters:
            if spec.parameter_id == parameter_id:
                return spec
        _wrong(
            "E-MAP-001",
            f"registry/{parameter_id}",
            "a declared parameter",
            parameter_id,
            remedy="Unknown parameters are rejected instead of silently defaulted.",
        )
        raise AssertionError("unreachable")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "version": self.version,
            "parameters": [spec.to_dict() for spec in self.parameters],
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


# ---------------------------------------------------------------------------
# Cell-line input mapping and profiles


@dataclass(frozen=True)
class CellInputMapping:
    """One declared input -> measurement -> bounded transform mapping."""

    input_id: str
    module_id: str
    gene: str
    feature_kind: str
    dataset_column: str
    transform: str
    reference_value: float | None
    missing_policy: str
    gating: bool
    applicable_context: tuple[str, ...]
    description: str

    def __post_init__(self) -> None:
        _text(self.input_id, "mapping/input_id", pattern=_LOWER_ID)
        _text(self.module_id, "mapping/module_id", pattern=_IDENTIFIER)
        _text(self.gene, "mapping/gene", pattern=_GENE)
        if self.feature_kind not in graph.FEATURE_KINDS:
            _wrong("E-SCHEMA-001", "mapping/feature_kind", sorted(graph.FEATURE_KINDS), self.feature_kind)
        expected_column = DATASET_COLUMNS[self.feature_kind]
        if self.dataset_column != expected_column:
            _wrong("E-SCHEMA-001", "mapping/dataset_column", expected_column, self.dataset_column)
        if self.transform not in FEATURE_TRANSFORMS[self.feature_kind]:
            _wrong(
                "E-SCHEMA-001",
                "mapping/transform",
                sorted(FEATURE_TRANSFORMS[self.feature_kind]),
                self.transform,
            )
        _boolean(self.gating, "mapping/gating")
        if self.gating:
            if self.missing_policy != "refuse":
                _wrong(
                    "E-EVIDENCE-001",
                    "mapping/missing_policy",
                    "refuse",
                    self.missing_policy,
                    remedy="A gating input can never be imputed from a training mean.",
                )
        else:
            if self.feature_kind == "hotspot":
                if self.missing_policy not in {"absence_means_not_mutated", "impute_training_median"}:
                    _wrong(
                        "E-SCHEMA-001",
                        "mapping/missing_policy",
                        ["absence_means_not_mutated", "impute_training_median"],
                        self.missing_policy,
                    )
            elif self.missing_policy != "impute_training_median":
                _wrong(
                    "E-SCHEMA-001",
                    "mapping/missing_policy",
                    "impute_training_median",
                    self.missing_policy,
                )
        if self.missing_policy == "impute_training_median" and self.reference_value is None:
            _wrong(
                "E-SCHEMA-001",
                "mapping/reference_value",
                "a frozen imputation reference",
                None,
                remedy="An imputed proxy needs a declared training reference value.",
            )
        if self.reference_value is not None:
            _unit_interval(self.reference_value, "mapping/reference_value")
        _contexts(self.applicable_context, "mapping/applicable_context")
        _text(self.description, "mapping/description")

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_id": self.input_id,
            "module_id": self.module_id,
            "gene": self.gene,
            "feature_kind": self.feature_kind,
            "dataset_column": self.dataset_column,
            "transform": self.transform,
            "reference_value": self.reference_value,
            "missing_policy": self.missing_policy,
            "gating": self.gating,
            "applicable_context": list(self.applicable_context),
            "description": self.description,
        }


@dataclass(frozen=True)
class CellLineInputProfile:
    """One synthetic/real cell-line input row (all mapped inputs declared)."""

    cell_line_id: str
    values: Mapping[str, float | None]

    def __post_init__(self) -> None:
        _text(self.cell_line_id, "profile/cell_line_id", pattern=_CELL_LINE_ID)
        if not isinstance(self.values, Mapping):
            _wrong("E-SCHEMA-001", "profile/values", "a mapping of input_id -> value", type(self.values).__name__)
        for input_id, value in self.values.items():
            _text(input_id, "profile/values/input_id", pattern=_LOWER_ID)
            if input_id not in INPUT_MAPPING_MAP:
                _wrong(
                    "E-MAP-001",
                    f"profile/{self.cell_line_id}/{input_id}",
                    "a mapped cell-line input",
                    input_id,
                )
            if value is not None:
                _unit_interval(value, f"profile/{self.cell_line_id}/{input_id}")
        missing = set(INPUT_MAPPING_MAP) - set(self.values)
        if missing:
            _wrong(
                "E-MAP-001",
                f"profile/{self.cell_line_id}",
                "every declared cell-line input (missing values stay explicit None)",
                sorted(missing),
                remedy="Missing profile inputs are declared as None, never omitted.",
            )
        object.__setattr__(
            self, "values", MappingProxyType({key: self.values[key] for key in self.values})
        )

    def value(self, input_id: str) -> float | None:
        if input_id not in self.values:
            _wrong(
                "E-MAP-001",
                f"profile/{self.cell_line_id}/{input_id}",
                "a mapped cell-line input",
                input_id,
            )
        return self.values[input_id]

    @property
    def missing_inputs(self) -> tuple[str, ...]:
        return tuple(input_id for input_id in sorted(self.values) if self.values[input_id] is None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_line_id": self.cell_line_id,
            "values": {key: self.values[key] for key in sorted(self.values)},
        }


# ---------------------------------------------------------------------------
# Drug annotation, adjudication and mapping table


@dataclass(frozen=True)
class DrugAnnotation:
    """One raw annotation row before adjudication (PRISM annotation analogue)."""

    canonical_id: str
    broad_id: str
    name: str
    moa: str
    target_genes: tuple[str, ...]
    apparent_selectivity: str
    action: str
    dose_interval_uM: tuple[float, float] | None
    evidence_id: str
    adjudicator: str
    adjudication_version: str
    dimer_paradox_risk: bool = False

    def __post_init__(self) -> None:
        _text(self.canonical_id, "annotation/canonical_id", pattern=_CANONICAL_DRUG)
        _text(self.broad_id, "annotation/broad_id", pattern=_BROAD_ID)
        _text(self.name, "annotation/name")
        _text(self.moa, "annotation/moa")
        _sequence_of_text(self.target_genes, "annotation/target_genes", minimum=1, pattern=_GENE)
        if self.apparent_selectivity not in SELECTIVITIES:
            _wrong("E-SCHEMA-001", "annotation/apparent_selectivity", sorted(SELECTIVITIES), self.apparent_selectivity)
        if self.action not in DRUG_ACTIONS:
            _wrong("E-SCHEMA-001", "annotation/action", sorted(DRUG_ACTIONS), self.action)
        if self.dose_interval_uM is not None:
            if not isinstance(self.dose_interval_uM, tuple) or len(self.dose_interval_uM) != 2:
                _wrong("E-SCHEMA-001", "annotation/dose_interval_uM", "(lower, upper)", self.dose_interval_uM)
            lower = _number(self.dose_interval_uM[0], "annotation/dose_interval_uM/lower")
            upper = _number(self.dose_interval_uM[1], "annotation/dose_interval_uM/upper")
            if not 0.0 < lower < upper:
                _wrong(
                    "E-SCHEMA-001",
                    "annotation/dose_interval_uM",
                    "0 < lower < upper",
                    (lower, upper),
                )
            object.__setattr__(self, "dose_interval_uM", (lower, upper))
        _text(self.evidence_id, "annotation/evidence_id", pattern=_LOWER_ID)
        _text(self.adjudicator, "annotation/adjudicator")
        _text(self.adjudication_version, "annotation/adjudication_version")
        _boolean(self.dimer_paradox_risk, "annotation/dimer_paradox_risk")

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_id": self.canonical_id,
            "broad_id": self.broad_id,
            "name": self.name,
            "moa": self.moa,
            "target_genes": list(self.target_genes),
            "apparent_selectivity": self.apparent_selectivity,
            "action": self.action,
            "dose_interval_uM": None if self.dose_interval_uM is None else list(self.dose_interval_uM),
            "evidence_id": self.evidence_id,
            "adjudicator": self.adjudicator,
            "adjudication_version": self.adjudication_version,
            "dimer_paradox_risk": self.dimer_paradox_risk,
        }


@dataclass(frozen=True)
class DrugClassSpec:
    """One declared first-version drug class and its fixed graph placement."""

    class_id: str
    label: str
    module_id: str
    target_node: str
    target_genes: tuple[str, ...]
    action: str
    allowed_selectivities: tuple[str, ...]
    moa_token: str
    description: str

    def __post_init__(self) -> None:
        _text(self.class_id, "drug_class/class_id", pattern=_LOWER_ID)
        _text(self.label, "drug_class/label")
        _text(self.module_id, "drug_class/module_id", pattern=_IDENTIFIER)
        _text(self.target_node, "drug_class/target_node", pattern=_NODE_ID)
        _sequence_of_text(self.target_genes, "drug_class/target_genes", minimum=1, pattern=_GENE)
        if self.action not in DRUG_ACTIONS - {"activation"}:
            _wrong("E-SCHEMA-001", "drug_class/action", ["inhibition", "poison"], self.action)
        if not self.allowed_selectivities:
            _wrong("E-SCHEMA-001", "drug_class/allowed_selectivities", "a non-empty tuple", self.allowed_selectivities)
        for selectivity in self.allowed_selectivities:
            if selectivity not in SELECTIVITIES:
                _wrong("E-SCHEMA-001", "drug_class/allowed_selectivities", sorted(SELECTIVITIES), selectivity)
        _text(self.moa_token, "drug_class/moa_token")
        _text(self.description, "drug_class/description")

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "label": self.label,
            "module_id": self.module_id,
            "target_node": self.target_node,
            "target_genes": list(self.target_genes),
            "action": self.action,
            "allowed_selectivities": list(self.allowed_selectivities),
            "moa_token": self.moa_token,
            "description": self.description,
        }


@dataclass(frozen=True)
class DrugSpec:
    """One adjudicated or UNADJUDICATED drug mapping row."""

    canonical_id: str
    broad_id: str
    name: str
    moa: str
    status: str
    action: str
    selectivity: str
    target_genes: tuple[str, ...]
    dose_interval_uM: tuple[float, float] | None
    evidence_id: str
    adjudicator: str
    adjudication_version: str
    drug_class: str | None = None
    module_id: str | None = None
    target_node: str | None = None
    applicable_contexts: tuple[str, ...] = ("generic",)
    reasons: tuple[str, ...] = ()
    evidence_verified: bool = False
    black_box: bool = False

    def __post_init__(self) -> None:
        _text(self.canonical_id, "drug/canonical_id", pattern=_CANONICAL_DRUG)
        _text(self.broad_id, "drug/broad_id", pattern=_BROAD_ID)
        _text(self.name, "drug/name")
        _text(self.moa, "drug/moa")
        if self.status not in ADJUDICATION_STATUSES:
            _wrong("E-SCHEMA-001", "drug/status", sorted(ADJUDICATION_STATUSES), self.status)
        if self.action not in DRUG_ACTIONS:
            _wrong("E-SCHEMA-001", "drug/action", sorted(DRUG_ACTIONS), self.action)
        if self.selectivity not in SELECTIVITIES:
            _wrong("E-SCHEMA-001", "drug/selectivity", sorted(SELECTIVITIES), self.selectivity)
        _sequence_of_text(self.target_genes, "drug/target_genes", minimum=1, pattern=_GENE)
        if self.dose_interval_uM is not None:
            if not isinstance(self.dose_interval_uM, tuple) or len(self.dose_interval_uM) != 2:
                _wrong("E-SCHEMA-001", "drug/dose_interval_uM", "(lower, upper)", self.dose_interval_uM)
            lower = _number(self.dose_interval_uM[0], "drug/dose_interval_uM/lower")
            upper = _number(self.dose_interval_uM[1], "drug/dose_interval_uM/upper")
            if not 0.0 < lower < upper:
                _wrong("E-SCHEMA-001", "drug/dose_interval_uM", "0 < lower < upper", (lower, upper))
            object.__setattr__(self, "dose_interval_uM", (lower, upper))
        _text(self.evidence_id, "drug/evidence_id", pattern=_LOWER_ID)
        _text(self.adjudicator, "drug/adjudicator")
        _text(self.adjudication_version, "drug/adjudication_version")
        _contexts(self.applicable_contexts, "drug/applicable_contexts")
        _boolean(self.evidence_verified, "drug/evidence_verified")
        _boolean(self.black_box, "drug/black_box")
        if self.black_box:
            _wrong(
                "E-EVIDENCE-001",
                "drug/black_box",
                False,
                True,
                remedy="Stage O declares black_box=false; a black-box perturbation needs a signed exception.",
            )
        if not isinstance(self.reasons, tuple):
            _wrong("E-SCHEMA-001", "drug/reasons", "a tuple", type(self.reasons).__name__)
        for reason in self.reasons:
            _text(reason, "drug/reasons")
        if self.status == "ADJUDICATED":
            if self.reasons:
                _wrong("E-SCHEMA-001", "drug/reasons", "no reason for an adjudicated drug", self.reasons)
            if self.drug_class is None or self.module_id is None or self.target_node is None:
                _wrong(
                    "E-SCHEMA-001",
                    "drug/mapping",
                    "declared class, module and target node for an adjudicated drug",
                    None,
                )
            if self.drug_class not in DRUG_CLASS_MAP:
                _wrong("E-MAP-001", "drug/drug_class", list(DRUG_CLASS_IDS), self.drug_class)
            class_spec = DRUG_CLASS_MAP[self.drug_class]
            if self.module_id != class_spec.module_id:
                _wrong("E-MAP-001", "drug/module_id", class_spec.module_id, self.module_id)
            if self.target_node != class_spec.target_node:
                _wrong("E-MAP-001", "drug/target_node", class_spec.target_node, self.target_node)
            if self.action != class_spec.action:
                _wrong("E-EVIDENCE-001", "drug/action", class_spec.action, self.action)
            if not set(self.target_genes) <= set(class_spec.target_genes):
                _wrong(
                    "E-MAP-001",
                    "drug/target_genes",
                    list(class_spec.target_genes),
                    list(self.target_genes),
                )
            if self.selectivity not in class_spec.allowed_selectivities:
                _wrong(
                    "E-EVIDENCE-001",
                    "drug/selectivity",
                    list(class_spec.allowed_selectivities),
                    self.selectivity,
                )
        else:
            if not self.reasons:
                _wrong("E-EVIDENCE-001", "drug/reasons", "a non-empty UNADJUDICATED reason tuple", self.reasons)
            unknown = set(self.reasons) - UNADJUDICATED_REASONS
            if unknown:
                _wrong("E-SCHEMA-001", "drug/reasons", sorted(UNADJUDICATED_REASONS), sorted(unknown))
            if self.drug_class is not None and self.drug_class not in DRUG_CLASS_IDS:
                _wrong("E-MAP-001", "drug/drug_class", list(DRUG_CLASS_IDS), self.drug_class)

    @property
    def is_adjudicated(self) -> bool:
        return self.status == "ADJUDICATED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_id": self.canonical_id,
            "broad_id": self.broad_id,
            "name": self.name,
            "moa": self.moa,
            "status": self.status,
            "action": self.action,
            "selectivity": self.selectivity,
            "target_genes": list(self.target_genes),
            "dose_interval_uM": None if self.dose_interval_uM is None else list(self.dose_interval_uM),
            "evidence_id": self.evidence_id,
            "adjudicator": self.adjudicator,
            "adjudication_version": self.adjudication_version,
            "drug_class": self.drug_class,
            "module_id": self.module_id,
            "target_node": self.target_node,
            "applicable_contexts": list(self.applicable_contexts),
            "reasons": list(self.reasons),
            "evidence_verified": self.evidence_verified,
            "black_box": self.black_box,
        }


DRUG_CLASS_SPECS: tuple[DrugClassSpec, ...] = (
    DrugClassSpec(
        class_id="raf_inhibitor",
        label="Selective RAF inhibitor",
        module_id=graph.ERK_MODULE.module_id,
        target_node="RAF",
        target_genes=("BRAF", "RAF1"),
        action="inhibition",
        allowed_selectivities=("isoform_selective",),
        moa_token="raf inhibitor",
        description="A selective RAF inhibitor acts on the RAF node; a monomer-selective RAF inhibitor with unresolved dimer paradox stops at the mapping gate.",
    ),
    DrugClassSpec(
        class_id="mek_inhibitor",
        label="Selective MEK inhibitor",
        module_id=graph.ERK_MODULE.module_id,
        target_node="MEK",
        target_genes=("MAP2K1", "MAP2K2"),
        action="inhibition",
        allowed_selectivities=("isoform_selective",),
        moa_token="mek inhibitor",
        description="A selective MEK1/2 inhibitor acts on the MEK node.",
    ),
    DrugClassSpec(
        class_id="pi3k_alpha_inhibitor",
        label="Selective PI3K alpha inhibitor",
        module_id=graph.PI3K_MODULE.module_id,
        target_node="PI3K_ALPHA",
        target_genes=("PIK3CA",),
        action="inhibition",
        allowed_selectivities=("isoform_selective",),
        moa_token="pi3k alpha inhibitor",
        description="A PI3K alpha-selective inhibitor acts on the PI3K alpha node and is never mapped onto pan-AKT.",
    ),
    DrugClassSpec(
        class_id="cdk4_6_inhibitor",
        label="Selective CDK4/6 inhibitor",
        module_id=graph.CDK_MODULE.module_id,
        target_node="CDK46",
        target_genes=("CDK4", "CDK6"),
        action="inhibition",
        allowed_selectivities=("isoform_selective",),
        moa_token="cdk4/6 inhibitor",
        description="A CDK4/6-selective inhibitor acts on the CDK4/6 node; pan-CDK inhibitors are out of scope.",
    ),
    DrugClassSpec(
        class_id="top1_poison",
        label="TOP1 poison",
        module_id=graph.DNA_MODULE.module_id,
        target_node="TOP1_POISON",
        target_genes=("TOP1",),
        action="poison",
        allowed_selectivities=("isoform_selective",),
        moa_token="top1 poison",
        description="A TOP1 poison enters as poison-complex occupancy; a catalytic TOP1 inhibitor is not admitted.",
    ),
    DrugClassSpec(
        class_id="top2_poison",
        label="TOP2 poison",
        module_id=graph.DNA_MODULE.module_id,
        target_node="TOP2_POISON",
        target_genes=("TOP2A",),
        action="poison",
        allowed_selectivities=("isoform_selective",),
        moa_token="top2 poison",
        description="A TOP2 poison enters as poison-complex occupancy; catalytic TOP2 inhibitors are not admitted.",
    ),
    DrugClassSpec(
        class_id="bcl2_inhibitor",
        label="Selective BCL2 inhibitor",
        module_id=graph.DNA_MODULE.module_id,
        target_node="BCL2",
        target_genes=("BCL2",),
        action="inhibition",
        allowed_selectivities=("isoform_selective",),
        moa_token="bcl2 inhibitor",
        description="A BCL2-selective inhibitor reduces the anti-apoptotic gate and therefore increases MOMP drive.",
    ),
)

DRUG_CLASS_MAP: Mapping[str, DrugClassSpec] = MappingProxyType(
    {spec.class_id: spec for spec in DRUG_CLASS_SPECS}
)


@dataclass(frozen=True)
class DrugMappingTable:
    """Frozen annotation -> adjudicated/UNADJUDICATED drug table."""

    schema: str
    version: str
    annotations: tuple[DrugAnnotation, ...]
    drugs: tuple[DrugSpec, ...]

    def __post_init__(self) -> None:
        if self.schema != DRUG_MAPPING_SCHEMA:
            _wrong("E-SCHEMA-001", "drug_table/schema", DRUG_MAPPING_SCHEMA, self.schema)
        _text(self.version, "drug_table/version")
        if not isinstance(self.annotations, tuple) or not self.annotations:
            _wrong("E-SCHEMA-001", "drug_table/annotations", "a non-empty tuple", self.annotations)
        if not isinstance(self.drugs, tuple) or not self.drugs:
            _wrong("E-SCHEMA-001", "drug_table/drugs", "a non-empty tuple", self.drugs)
        canonical = [annotation.canonical_id for annotation in self.annotations]
        broad = [annotation.broad_id for annotation in self.annotations]
        if len(set(canonical)) != len(canonical):
            _wrong("E-MAP-001", "drug_table/annotations", "unique canonical ids", canonical)
        if len(set(broad)) != len(broad):
            _wrong("E-MAP-001", "drug_table/annotations", "unique broad ids", broad)
        drug_ids = [drug.canonical_id for drug in self.drugs]
        if len(set(drug_ids)) != len(drug_ids):
            _wrong("E-MAP-001", "drug_table/drugs", "unique drug ids", drug_ids)
        if set(drug_ids) != set(canonical):
            _wrong("E-MAP-001", "drug_table/drugs", "one drug per annotation", sorted(set(canonical) - set(drug_ids)))
        adjudicated = [drug.canonical_id for drug in self.drugs if drug.is_adjudicated]
        unadjudicated = [drug.canonical_id for drug in self.drugs if not drug.is_adjudicated]
        if not adjudicated or not unadjudicated:
            _wrong(
                "E-EVIDENCE-001",
                "drug_table/drugs",
                "both adjudicated and UNADJUDICATED drugs",
                {"adjudicated": len(adjudicated), "unadjudicated": len(unadjudicated)},
            )
        for drug in self.drugs:
            if not drug.is_adjudicated:
                continue
            module = graph.MODULE_MAP.get(drug.module_id or "")
            if module is None:
                _wrong("E-MAP-001", "drug_table/modules", "a declared module", drug.module_id)
            if drug.target_node not in module.node_map:
                _wrong("E-MAP-001", "drug_table/target_node", "a declared target node", drug.target_node)
            if not module.node_map[drug.target_node].drug_target_eligible:
                _wrong(
                    "E-EVIDENCE-001",
                    f"drug_table/{drug.canonical_id}/target_node",
                    "a drug-target-eligible node",
                    drug.target_node,
                )
            if drug.evidence_id not in EVIDENCE_INDEX:
                _wrong(
                    "E-REF-001",
                    f"drug_table/{drug.canonical_id}/evidence_id",
                    "a declared evidence record",
                    drug.evidence_id,
                )

    @property
    def adjudicated(self) -> tuple[DrugSpec, ...]:
        return tuple(drug for drug in self.drugs if drug.is_adjudicated)

    @property
    def unadjudicated(self) -> tuple[DrugSpec, ...]:
        return tuple(drug for drug in self.drugs if not drug.is_adjudicated)

    @property
    def adjudicated_ids(self) -> tuple[str, ...]:
        return tuple(drug.canonical_id for drug in self.adjudicated)

    @property
    def unadjudicated_ids(self) -> tuple[str, ...]:
        return tuple(drug.canonical_id for drug in self.unadjudicated)

    def by_id(self, canonical_id: str) -> DrugSpec:
        for drug in self.drugs:
            if drug.canonical_id == canonical_id:
                return drug
        _wrong("E-MAP-001", f"drug_table/{canonical_id}", "a declared drug", canonical_id)
        raise AssertionError("unreachable")

    @property
    def drug_mapping_hash(self) -> str:
        return stable_digest({"drugs": [drug.to_dict() for drug in self.drugs]})

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "version": self.version,
            "admissible_dose_interval_uM": list(ADMISSIBLE_DOSE_INTERVAL_UM),
            "annotations": [annotation.to_dict() for annotation in self.annotations],
            "drugs": [drug.to_dict() for drug in self.drugs],
            "drug_mapping_hash": self.drug_mapping_hash,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


def _drug_parameter_token(canonical_id: str) -> str:
    token = re.sub(r"[^a-z0-9]+", "_", canonical_id.lower()).strip("_")
    if not token:
        _wrong("E-SCHEMA-001", "drug_parameter_token", "a non-empty token", canonical_id)
    return token


def adjudicate(annotation: DrugAnnotation) -> DrugSpec:
    """Adjudicate one annotation into a mapped or ``UNADJUDICATED`` drug.

    The declared MOA token is the only class source; target genes, selectivity,
    action direction, dose interval and the RAF dimer-paradox flag are checked
    independently.  Every failed condition is recorded as a reason; the drug
    still exists in the table so that its exclusion is auditable.
    """

    reasons: list[str] = []
    evidence = EVIDENCE_INDEX.get(annotation.evidence_id)
    evidence_verified = bool(evidence is not None and evidence.verified)
    if evidence is None:
        reasons.append("evidence_missing")
    class_id = MOA_TOKENS.get(annotation.moa.strip().lower())
    class_spec = DRUG_CLASS_MAP.get(class_id) if class_id is not None else None
    if class_spec is None:
        reasons.append("moa_not_declared")
    if annotation.action not in DRUG_ACTIONS:
        reasons.append("action_not_declared")
    if annotation.apparent_selectivity == "multi_target":
        reasons.append("multi_target_unclosed_paths")
    elif annotation.apparent_selectivity == "pan_family":
        reasons.append("pan_family_out_of_scope")
    elif class_spec is not None and annotation.apparent_selectivity not in class_spec.allowed_selectivities:
        reasons.append("selectivity_not_declared")
    if class_spec is not None:
        if annotation.action != class_spec.action:
            reasons.append("action_sign_conflict")
        if not annotation.target_genes:
            reasons.append("target_annotation_missing")
        elif not set(annotation.target_genes) <= set(class_spec.target_genes):
            reasons.append("target_class_conflict")
    if annotation.dose_interval_uM is None:
        reasons.append("dose_interval_missing")
    else:
        lower, upper = annotation.dose_interval_uM
        admissible_lower, admissible_upper = ADMISSIBLE_DOSE_INTERVAL_UM
        if not (
            admissible_lower < lower
            and lower < upper
            and upper <= admissible_upper
        ):
            reasons.append("dose_interval_out_of_range")
    if annotation.dimer_paradox_risk:
        reasons.append("raf_dimer_mechanism_missing")
    # Deduplicate while preserving declaration order.
    ordered: list[str] = []
    for reason in reasons:
        if reason not in ordered:
            ordered.append(reason)
    if ordered:
        return DrugSpec(
            canonical_id=annotation.canonical_id,
            broad_id=annotation.broad_id,
            name=annotation.name,
            moa=annotation.moa,
            status="UNADJUDICATED",
            action=annotation.action,
            selectivity=annotation.apparent_selectivity,
            target_genes=annotation.target_genes,
            dose_interval_uM=annotation.dose_interval_uM,
            evidence_id=annotation.evidence_id,
            adjudicator=annotation.adjudicator,
            adjudication_version=annotation.adjudication_version,
            drug_class=class_id,
            module_id=class_spec.module_id if class_spec is not None else None,
            target_node=class_spec.target_node if class_spec is not None else None,
            reasons=tuple(ordered),
            evidence_verified=evidence_verified,
        )
    assert class_spec is not None  # guaranteed by moa_not_declared
    return DrugSpec(
        canonical_id=annotation.canonical_id,
        broad_id=annotation.broad_id,
        name=annotation.name,
        moa=annotation.moa,
        status="ADJUDICATED",
        action=annotation.action,
        selectivity=annotation.apparent_selectivity,
        target_genes=annotation.target_genes,
        dose_interval_uM=annotation.dose_interval_uM,
        evidence_id=annotation.evidence_id,
        adjudicator=annotation.adjudicator,
        adjudication_version=annotation.adjudication_version,
        drug_class=class_id,
        module_id=class_spec.module_id,
        target_node=class_spec.target_node,
        evidence_verified=evidence_verified,
    )


# ---------------------------------------------------------------------------
# Frozen declarations: drugs, parameters, input mappings, synthetic profiles


def _annotation(
    canonical_id: str,
    broad_id: str,
    name: str,
    moa: str,
    target_genes: tuple[str, ...],
    *,
    apparent_selectivity: str = "isoform_selective",
    action: str = "inhibition",
    dose_interval_uM: tuple[float, float] | None = (0.001, 30.0),
    evidence_id: str,
    dimer_paradox_risk: bool = False,
) -> DrugAnnotation:
    return DrugAnnotation(
        canonical_id=canonical_id,
        broad_id=broad_id,
        name=name,
        moa=moa,
        target_genes=target_genes,
        apparent_selectivity=apparent_selectivity,
        action=action,
        dose_interval_uM=dose_interval_uM,
        evidence_id=evidence_id,
        adjudicator="Stage O-2 fixture adjudicator",
        adjudication_version="1.0.0",
        dimer_paradox_risk=dimer_paradox_risk,
    )


DRUG_ANNOTATIONS: tuple[DrugAnnotation, ...] = (
    _annotation("SYN-RAF-1", "BRD-K9000001", "synthetic selective RAF inhibitor",
                "RAF inhibitor", ("BRAF",), evidence_id="drug_raf_inhibitor_review"),
    _annotation("SYN-MEK-1", "BRD-K9000002", "synthetic selective MEK inhibitor",
                "MEK inhibitor", ("MAP2K1", "MAP2K2"), dose_interval_uM=(0.0005, 10.0),
                evidence_id="drug_mek_inhibitor_review"),
    _annotation("SYN-PI3KA-1", "BRD-K9000003", "synthetic selective PI3K alpha inhibitor",
                "PI3K alpha inhibitor", ("PIK3CA",), dose_interval_uM=(0.01, 30.0),
                evidence_id="drug_pi3k_alpha_review"),
    _annotation("SYN-CDK46-1", "BRD-K9000004", "synthetic selective CDK4/6 inhibitor",
                "CDK4/6 inhibitor", ("CDK4", "CDK6"), dose_interval_uM=(0.01, 10.0),
                evidence_id="drug_cdk4_6_review"),
    _annotation("SYN-TOP1-1", "BRD-K9000005", "synthetic TOP1 poison",
                "TOP1 poison", ("TOP1",), action="poison", dose_interval_uM=(0.001, 10.0),
                evidence_id="drug_top1_poison_review"),
    _annotation("SYN-TOP2-1", "BRD-K9000006", "synthetic TOP2 poison",
                "TOP2 poison", ("TOP2A",), action="poison", dose_interval_uM=(0.01, 100.0),
                evidence_id="drug_top2_poison_review"),
    _annotation("SYN-BCL2-1", "BRD-K9000007", "synthetic selective BCL2 inhibitor",
                "BCL2 inhibitor", ("BCL2",), dose_interval_uM=(0.01, 10.0),
                evidence_id="drug_bcl2_review"),
    # --- declared UNADJUDICATED cases -------------------------------------
    _annotation("SYN-PANCDK-1", "BRD-K9000008", "synthetic pan-CDK inhibitor",
                "CDK4/6 inhibitor", ("CDK1", "CDK2", "CDK4", "CDK6", "CDK9"),
                apparent_selectivity="pan_family", evidence_id="drug_pan_cdk_review"),
    _annotation("SYN-DUALPI3K-1", "BRD-K9000009", "synthetic dual PI3K/mTOR inhibitor",
                "PI3K alpha inhibitor", ("PIK3CA", "MTOR"),
                apparent_selectivity="multi_target", evidence_id="drug_dual_pi3k_mtor_review"),
    _annotation("SYN-AKT-1", "BRD-K9000010", "synthetic pan-AKT inhibitor",
                "AKT inhibitor", ("AKT1", "AKT2", "AKT3"),
                evidence_id="drug_akt_review"),
    _annotation("SYN-PI3KA-2", "BRD-K9000011", "synthetic PI3K alpha inhibitor with AKT annotation",
                "PI3K alpha inhibitor", ("PIK3CA", "AKT1"),
                evidence_id="drug_pi3k_alpha_akt_annotation_review"),
    _annotation("SYN-RAF-2", "BRD-K9000012", "synthetic monomer-selective RAF inhibitor",
                "RAF inhibitor", ("BRAF",), evidence_id="drug_raf_dimer_review",
                dimer_paradox_risk=True),
    _annotation("SYN-TOPCAT-1", "BRD-K9000013", "synthetic topoisomerase catalytic inhibitor",
                "topoisomerase catalytic inhibitor", ("TOP1",),
                evidence_id="drug_top_catalytic_review"),
    _annotation("SYN-TOP1-2", "BRD-K9000014", "synthetic TOP1 poison above the dose window",
                "TOP1 poison", ("TOP1",), action="poison", dose_interval_uM=(100.0, 1000.0),
                evidence_id="drug_top1_poison_review"),
    _annotation("SYN-RAF-3", "BRD-K9000015", "synthetic RAF activator annotation",
                "RAF inhibitor", ("BRAF",), action="activation",
                evidence_id="drug_raf_action_conflict_review"),
)

_DRUG_EVIDENCE = (
    graph.EvidenceRecord(
        evidence_id="drug_raf_inhibitor_review",
        kind="structural_declaration",
        stable_id="docs/design/stage-o-multi-module-pathways.md §3.2",
        release=graph.UNRESOLVED_RELEASE,
        display_name="Selective RAF inhibitor adjudication review",
        locator="design §3.2 drug table and mapping gate",
        summary="Declared fixture adjudication for a selective RAF inhibitor; real primary pharmacology evidence belongs to O-5.",
    ),
    graph.EvidenceRecord(
        evidence_id="drug_mek_inhibitor_review",
        kind="structural_declaration",
        stable_id="docs/design/stage-o-multi-module-pathways.md §3.2",
        release=graph.UNRESOLVED_RELEASE,
        display_name="Selective MEK inhibitor adjudication review",
        locator="design §3.2 drug table and mapping gate",
        summary="Declared fixture adjudication for a selective MEK inhibitor.",
    ),
    graph.EvidenceRecord(
        evidence_id="drug_pi3k_alpha_review",
        kind="structural_declaration",
        stable_id="docs/design/stage-o-multi-module-pathways.md §3.2",
        release=graph.UNRESOLVED_RELEASE,
        display_name="Selective PI3K alpha inhibitor adjudication review",
        locator="design §3.2: a PI3K alpha-selective drug is never mapped to pan-AKT",
        summary="Declared fixture adjudication for a PI3K alpha-selective inhibitor.",
    ),
    graph.EvidenceRecord(
        evidence_id="drug_cdk4_6_review",
        kind="structural_declaration",
        stable_id="docs/design/stage-o-multi-module-pathways.md §3.2",
        release=graph.UNRESOLVED_RELEASE,
        display_name="Selective CDK4/6 inhibitor adjudication review",
        locator="design §3.2: CDK4/6 drugs exclude pan-CDK drugs",
        summary="Declared fixture adjudication for a CDK4/6-selective inhibitor.",
    ),
    graph.EvidenceRecord(
        evidence_id="drug_top1_poison_review",
        kind="structural_declaration",
        stable_id="docs/design/stage-o-multi-module-pathways.md §3.2",
        release=graph.UNRESOLVED_RELEASE,
        display_name="TOP1 poison adjudication review",
        locator="design §3.2: TOP poisons and catalytic inhibitors are separated",
        summary="Declared fixture adjudication for a TOP1 poison.",
    ),
    graph.EvidenceRecord(
        evidence_id="drug_top2_poison_review",
        kind="structural_declaration",
        stable_id="docs/design/stage-o-multi-module-pathways.md §3.2",
        release=graph.UNRESOLVED_RELEASE,
        display_name="TOP2 poison adjudication review",
        locator="design §3.2: TOP poisons and catalytic inhibitors are separated",
        summary="Declared fixture adjudication for a TOP2 poison.",
    ),
    graph.EvidenceRecord(
        evidence_id="drug_bcl2_review",
        kind="structural_declaration",
        stable_id="docs/design/stage-o-multi-module-pathways.md §3.1",
        release=graph.UNRESOLVED_RELEASE,
        display_name="BCL2 inhibitor adjudication review",
        locator="design §3.1 DNA damage row: BCL2 -| MOMP",
        summary="Declared fixture adjudication for a BCL2-selective inhibitor.",
    ),
    graph.EvidenceRecord(
        evidence_id="drug_pan_cdk_review",
        kind="structural_declaration",
        stable_id="docs/design/stage-o-multi-module-pathways.md §3.2",
        release=graph.UNRESOLVED_RELEASE,
        display_name="Pan-CDK exclusion review",
        locator="design §3.2: CDK4/6 drugs exclude pan-CDK drugs",
        summary="A pan-CDK annotation is refused because the declared class is CDK4/6-selective.",
    ),
    graph.EvidenceRecord(
        evidence_id="drug_dual_pi3k_mtor_review",
        kind="structural_declaration",
        stable_id="docs/design/stage-o-multi-module-pathways.md §3.2",
        release=graph.UNRESOLVED_RELEASE,
        display_name="Dual PI3K/mTOR exclusion review",
        locator="design §3.2: multi-target drugs need every major path closed",
        summary="A dual PI3K/mTOR annotation is refused because the mTOR path is not closed in this module.",
    ),
    graph.EvidenceRecord(
        evidence_id="drug_akt_review",
        kind="structural_declaration",
        stable_id="docs/design/stage-o-multi-module-pathways.md §3.2",
        release=graph.UNRESOLVED_RELEASE,
        display_name="Pan-AKT exclusion review",
        locator="design §3.2: an AKT-targeted drug needs its own declared class and path",
        summary="An AKT inhibitor has no declared first-version drug class and is refused rather than mapped onto PI3K alpha.",
    ),
    graph.EvidenceRecord(
        evidence_id="drug_pi3k_alpha_akt_annotation_review",
        kind="structural_declaration",
        stable_id="docs/design/stage-o-multi-module-pathways.md §3.2",
        release=graph.UNRESOLVED_RELEASE,
        display_name="PI3K alpha versus pan-AKT conflict review",
        locator="design §3.2: a PI3K alpha-selective drug cannot be mapped to pan-AKT",
        summary="An annotation that combines PIK3CA with AKT targets conflicts with the declared PI3K alpha class.",
    ),
    graph.EvidenceRecord(
        evidence_id="drug_raf_dimer_review",
        kind="structural_declaration",
        stable_id="docs/design/stage-o-multi-module-pathways.md §3.1",
        release=graph.UNRESOLVED_RELEASE,
        display_name="RAF dimer-paradox mapping gate",
        locator="design §3.1: monomer-selective RAF inhibition and RAS-active dimer activation are not mixed",
        summary="A monomer-selective RAF annotation without a declared dimer mechanism stays UNADJUDICATED.",
    ),
    graph.EvidenceRecord(
        evidence_id="drug_top_catalytic_review",
        kind="structural_declaration",
        stable_id="docs/design/stage-o-multi-module-pathways.md §3.2",
        release=graph.UNRESOLVED_RELEASE,
        display_name="Topoisomerase catalytic inhibitor exclusion review",
        locator="design §3.2: TOP poisons and catalytic inhibitors are separated",
        summary="A catalytic topoisomerase inhibitor is not a poison and is not admitted to the poison entry.",
    ),
    graph.EvidenceRecord(
        evidence_id="drug_raf_action_conflict_review",
        kind="structural_declaration",
        stable_id="docs/design/stage-o-multi-module-pathways.md §3.2",
        release=graph.UNRESOLVED_RELEASE,
        display_name="RAF action-sign conflict review",
        locator="design §3.2: an ambiguous or conflicting action sign is UNADJUDICATED",
        summary="A RAF annotation whose declared action is activation conflicts with the inhibitor class and is refused.",
    ),
)

#: The registry evidence index is the union of the graph evidence records and
#: the drug-adjudication evidence records.  It is never a resolved catalog
#: claim: every record is a declared evidence locator.
EVIDENCE_INDEX: Mapping[str, graph.EvidenceRecord] = MappingProxyType(
    {
        record.evidence_id: record
        for record in (*graph.EVIDENCE_RECORDS, *_DRUG_EVIDENCE)
    }
)


def _build_drug_table() -> DrugMappingTable:
    return DrugMappingTable(
        schema=DRUG_MAPPING_SCHEMA,
        version=REGISTRY_VERSION,
        annotations=DRUG_ANNOTATIONS,
        drugs=tuple(adjudicate(annotation) for annotation in DRUG_ANNOTATIONS),
    )


DRUG_TABLE = _build_drug_table()
DRUG_MAP: Mapping[str, DrugSpec] = MappingProxyType(
    {drug.canonical_id: drug for drug in DRUG_TABLE.drugs}
)


def _source(kind: str, reference: str) -> ParameterSource:
    return ParameterSource(kind=kind, reference=reference)


_FIXED_REFERENCE = (
    "docs/design/stage-o-multi-module-pathways.md §3.1-§3.2: declared scale "
    "convention (total pool and reference drive set to one; fixed constants "
    "are scale selections, not literature measurements)"
)
_FIT_REFERENCE = (
    "docs/design/stage-o-multi-module-pathways.md §3.2-§4: declared fit "
    "specification for an unmeasured effective quantity; estimated by O-3, "
    "not a default value"
)
_DERIVED_REFERENCE = (
    "docs/design/stage-o-multi-module-pathways.md §3.2: declared deterministic "
    "derivation from other registry parameters"
)

_MODULE_NET_GAINS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        graph.ERK_MODULE.module_id: (
            "erk_dusp6_feedback_gain",
            "erk_mapk_cascade",
        ),
        graph.PI3K_MODULE.module_id: (
            "pi3k_pten_consumption_gain",
            "pi3k_akt_pathway",
        ),
        graph.CDK_MODULE.module_id: (
            "cdk_rb_phosphorylation_gain",
            "cdk4_6_rb1_pathway",
        ),
        graph.DNA_MODULE.module_id: (
            "dna_damage_clearance_gain",
            "dna_damage_apoptosis_pathway",
        ),
    }
)
_GAIN_OWNERS: Mapping[str, str] = MappingProxyType(
    {
        "erk_dusp6_feedback_gain": "edge:erk_mapk_cascade:DUSP6_INHIBITS_ERK",
        "pi3k_pten_consumption_gain": "edge:pi3k_akt_pathway:PTEN_REMOVES_PIP3",
        "cdk_rb_phosphorylation_gain": "edge:cdk4_6_rb1_pathway:CYCLIN_CDK_PHOSPHORYLATES_RB",
        "dna_damage_clearance_gain": "edge:dna_damage_apoptosis_pathway:REPAIR_REMOVES_DAMAGE",
    }
)


def _fixed(
    parameter_id: str,
    module_id: str,
    owner: str,
    unit: str,
    role: str,
    value: float,
    *,
    context: tuple[str, ...] = ("generic",),
) -> ParameterSpec:
    return ParameterSpec(
        parameter_id=parameter_id,
        module_id=module_id,
        owner=owner,
        unit=unit,
        role=role,
        status="fixed",
        source=_source("preregistered_scale_convention", _FIXED_REFERENCE),
        applicable_context=context,
        value=value,
    )


def _fit(
    parameter_id: str,
    module_id: str,
    owner: str,
    unit: str,
    role: str,
    bounds: tuple[float, float],
    *,
    context: tuple[str, ...] = ("generic",),
) -> ParameterSpec:
    return ParameterSpec(
        parameter_id=parameter_id,
        module_id=module_id,
        owner=owner,
        unit=unit,
        role=role,
        status="fit",
        source=_source("fit_specification", _FIT_REFERENCE),
        applicable_context=context,
        bounds=bounds,
    )


def _derived(
    parameter_id: str,
    module_id: str,
    owner: str,
    unit: str,
    role: str,
    expression: str,
    depends_on: tuple[str, ...],
) -> ParameterSpec:
    return ParameterSpec(
        parameter_id=parameter_id,
        module_id=module_id,
        owner=owner,
        unit=unit,
        role=role,
        status="derived",
        source=_source("derived_definition", _DERIVED_REFERENCE),
        applicable_context=("generic",),
        expression=expression,
        depends_on=depends_on,
    )


def _build_parameters() -> ParameterRegistry:
    parameters: list[ParameterSpec] = [
        _fixed(
            "reference_drive",
            "module_set",
            "module_set:nodes",
            "dimensionless",
            "node_reference",
            1.0,
        ),
        _fixed(
            "edge_unit_stoichiometry",
            "module_set",
            "module_set:edges",
            "dimensionless",
            "edge_weight",
            1.0,
        ),
        _fixed(
            "drug_hill_exponent",
            "module_set",
            "module_set:drugs",
            "dimensionless",
            "drug_hill_exponent",
            1.0,
        ),
        _fit(
            "readout_proliferation_amplitude",
            "module_set",
            "module_set:readouts",
            "dimensionless",
            "readout_amplitude",
            (0.0, 10.0),
        ),
        _fit(
            "readout_death_amplitude",
            "module_set",
            "module_set:readouts",
            "dimensionless",
            "readout_amplitude",
            (0.0, 10.0),
        ),
        _fixed(
            "readout_death_threshold",
            "module_set",
            "module_set:readouts",
            "dimensionless",
            "readout_threshold",
            0.0,
        ),
        _fixed(
            "dna_checkpoint_threshold",
            graph.DNA_MODULE.module_id,
            "readout:dna_damage_apoptosis_pathway:dna_checkpoint_arrest",
            "dimensionless",
            "readout_threshold",
            0.5,
        ),
        _fixed(
            "dna_execution_threshold",
            graph.DNA_MODULE.module_id,
            "readout:dna_damage_apoptosis_pathway:dna_apoptotic_execution",
            "dimensionless",
            "readout_threshold",
            0.5,
        ),
        _fixed(
            "pi3k_phospholipid_pool",
            graph.PI3K_MODULE.module_id,
            "node:pi3k_akt_pathway:PIP3",
            "fraction_of_pool",
            "node_pool",
            1.0,
        ),
        _fixed(
            "cdk_rb_pool_reference",
            graph.CDK_MODULE.module_id,
            "node:cdk4_6_rb1_pathway:RB_ACTIVE",
            "fraction_of_pool",
            "node_pool",
            1.0,
        ),
        _fixed(
            "dna_repair_flux_cap",
            graph.DNA_MODULE.module_id,
            "node:dna_damage_apoptosis_pathway:REPAIR",
            "dimensionless",
            "node_capacity",
            0.8,
        ),
    ]
    for parameter_id, owner in _GAIN_OWNERS.items():
        module_id = owner.split(":")[1]
        parameters.append(
            _fit(
                parameter_id,
                module_id,
                owner,
                "dimensionless",
                "module_net_gain",
                (0.0, 10.0),
            )
        )
    for drug in DRUG_TABLE.adjudicated:
        token = _drug_parameter_token(drug.canonical_id)
        log_parameter = f"drug_log_potency_{token}"
        parameters.append(
            _fit(
                log_parameter,
                "module_set",
                f"drug:{drug.canonical_id}",
                "log10(uM)",
                "drug_log_potency",
                (-6.0, 2.0),
            )
        )
        parameters.append(
            _derived(
                f"drug_potency_um_{token}",
                "module_set",
                f"drug:{drug.canonical_id}",
                "uM",
                "drug_potency",
                f"10 ** {log_parameter}",
                (log_parameter,),
            )
        )
    return ParameterRegistry(
        schema=PARAMETER_REGISTRY_SCHEMA,
        version=REGISTRY_VERSION,
        parameters=tuple(parameters),
    )


PARAMETER_REGISTRY = _build_parameters()
PARAMETER_MAP: Mapping[str, ParameterSpec] = MappingProxyType(
    {spec.parameter_id: spec for spec in PARAMETER_REGISTRY.parameters}
)


def _build_input_mappings() -> tuple[CellInputMapping, ...]:
    mappings: list[CellInputMapping] = []
    seen: set[str] = set()
    for module in graph.MODULE_SET.modules:
        for requirement in module.cell_inputs:
            if requirement.input_id in seen:
                _wrong(
                    "E-MAP-001",
                    f"mapping/{requirement.input_id}",
                    "one mapping per module input",
                    "duplicate module input",
                )
            seen.add(requirement.input_id)
            if requirement.gating:
                missing_policy = "refuse"
                reference = None
            elif requirement.feature_kind == "hotspot":
                missing_policy = "absence_means_not_mutated"
                reference = DEFAULT_REFERENCE_VALUES["hotspot"]
            else:
                missing_policy = "impute_training_median"
                reference = DEFAULT_REFERENCE_VALUES[requirement.feature_kind]
            mappings.append(
                CellInputMapping(
                    input_id=requirement.input_id,
                    module_id=module.module_id,
                    gene=requirement.gene,
                    feature_kind=requirement.feature_kind,
                    dataset_column=DATASET_COLUMNS[requirement.feature_kind],
                    transform=DEFAULT_TRANSFORMS[requirement.feature_kind],
                    reference_value=reference,
                    missing_policy=missing_policy,
                    gating=requirement.gating,
                    applicable_context=("generic",),
                    description=requirement.description,
                )
            )
    return tuple(mappings)


INPUT_MAPPINGS: tuple[CellInputMapping, ...] = _build_input_mappings()
INPUT_MAPPING_MAP: Mapping[str, CellInputMapping] = MappingProxyType(
    {mapping.input_id: mapping for mapping in INPUT_MAPPINGS}
)
CELL_INPUT_HASH = stable_digest(
    {"mappings": [mapping.to_dict() for mapping in INPUT_MAPPINGS]}
)


def _default_input_value(mapping: CellInputMapping) -> float:
    if mapping.reference_value is not None:
        return mapping.reference_value
    if mapping.feature_kind == "functional_state":
        return 1.0
    return 0.5


def _profile(
    cell_line_id: str, overrides: Mapping[str, float | None]
) -> CellLineInputProfile:
    values = {mapping.input_id: _default_input_value(mapping) for mapping in INPUT_MAPPINGS}
    for input_id, value in overrides.items():
        if input_id not in INPUT_MAPPING_MAP:
            _wrong("E-MAP-001", f"profile/{cell_line_id}/{input_id}", "a mapped cell-line input", input_id)
        values[input_id] = value
    return CellLineInputProfile(cell_line_id=cell_line_id, values=values)


FIXTURE_PROFILES: tuple[CellLineInputProfile, ...] = (
    _profile(
        "ACH-900001",
        {
            "erk_braf_hotspot": 1.0,
            "pi3k_pten_functional_state": 1.0,
            "cdk_rb1_available_pool": 1.0,
            "dna_tp53_functional_state": 1.0,
        },
    ),
    _profile(
        "ACH-900002",
        {
            "erk_kras_hotspot": 1.0,
            "pi3k_pten_functional_state": 1.0,
            "cdk_rb1_available_pool": 1.0,
            "dna_tp53_functional_state": 1.0,
        },
    ),
    _profile(
        "ACH-900003",
        {
            "pi3k_pik3ca_activation": 1.0,
            "pi3k_pten_functional_state": 0.0,
            "cdk_rb1_available_pool": 0.0,
            "dna_tp53_functional_state": 0.0,
            "dna_slfn11_expression_z": 0.9,
        },
    ),
    _profile(
        "ACH-900004",
        {
            "erk_nras_hotspot": 1.0,
            "pi3k_pten_functional_state": None,
            "cdk_rb1_available_pool": None,
            "dna_tp53_functional_state": None,
        },
    ),
)
PROFILE_MAP: Mapping[str, CellLineInputProfile] = MappingProxyType(
    {profile.cell_line_id: profile for profile in FIXTURE_PROFILES}
)
MAPPING_HASH = stable_digest(
    {
        "cell_input_hash": CELL_INPUT_HASH,
        "drug_mapping_hash": DRUG_TABLE.drug_mapping_hash,
    }
)


# ---------------------------------------------------------------------------
# Owner / registry closure validation


def _owner_reason(owner: str) -> str | None:
    parts = owner.split(":")
    if owner == "module_set":
        return None
    if len(parts) == 3 and parts[0] in {"node", "edge", "readout"}:
        module_id = parts[1]
        module = graph.MODULE_MAP.get(module_id)
        if module is None:
            return "unknown_module"
        kind, node_id = parts[0], parts[2]
        if kind == "node" and node_id not in module.node_map:
            return "unknown_owner"
        if kind == "edge" and node_id not in module.edge_map:
            return "unknown_owner"
        if kind == "readout" and node_id not in module.readout_map:
            return "unknown_owner"
        return None
    if len(parts) == 2 and parts[0] in {"module_set", "module", "drug"}:
        if parts[0] == "module_set":
            return None if parts[1] in {"nodes", "edges", "readouts", "drugs", "modules"} else "unknown_owner"
        if parts[0] == "module":
            return None if parts[1] in graph.MODULE_MAP else "unknown_module"
        if parts[0] == "drug":
            return None if parts[1] in DRUG_MAP else "unknown_owner"
    return "unknown_owner"


def _owner_module_id(owner: str) -> str:
    parts = owner.split(":")
    if owner == "module_set":
        return "module_set"
    if parts[0] == "module_set":
        return "module_set"
    if parts[0] in {"node", "edge", "readout"} and len(parts) == 3:
        return parts[1]
    if parts[0] == "module" and len(parts) == 2:
        return parts[1]
    return "module_set"


def validate_registry_closure() -> tuple[str, ...]:
    """Return structural closure reasons (empty means the registries close)."""

    reasons: list[str] = []
    for spec in PARAMETER_REGISTRY.parameters:
        if not _OWNER.fullmatch(spec.owner):
            reasons.append(f"parameter_owner_format:{spec.parameter_id}")
            continue
        owner_reason = _owner_reason(spec.owner)
        if owner_reason is not None:
            reasons.append(f"parameter_owner_{owner_reason}:{spec.parameter_id}")
        if spec.module_id != _owner_module_id(spec.owner):
            reasons.append(f"parameter_module_mismatch:{spec.parameter_id}")
        if spec.is_derived:
            for dependency in spec.depends_on:
                if dependency not in PARAMETER_MAP:
                    reasons.append(f"parameter_dependency_unknown:{spec.parameter_id}")
    for module in graph.MODULE_SET.modules:
        for requirement in module.cell_inputs:
            if requirement.input_id not in INPUT_MAPPING_MAP:
                reasons.append(f"cell_input_unmapped:{requirement.input_id}")
        for node in module.nodes:
            if node.scale_parameter not in PARAMETER_MAP:
                reasons.append(f"node_scale_parameter_unknown:{node.node_id}")
            if node.threshold_parameter is not None and node.threshold_parameter not in PARAMETER_MAP:
                reasons.append(f"node_threshold_parameter_unknown:{node.node_id}")
        for edge in module.edges:
            if edge.weight_parameter not in PARAMETER_MAP:
                reasons.append(f"edge_weight_parameter_unknown:{edge.edge_id}")
    for mapping in INPUT_MAPPINGS:
        module = graph.MODULE_MAP.get(mapping.module_id)
        if module is None:
            reasons.append(f"mapping_module_unknown:{mapping.input_id}")
            continue
        if mapping.input_id not in module.cell_input_map:
            reasons.append(f"mapping_unregistered_input:{mapping.input_id}")
    for drug in DRUG_TABLE.drugs:
        if not drug.is_adjudicated:
            continue
        if drug.module_id not in graph.MODULE_MAP:
            reasons.append(f"drug_module_unknown:{drug.canonical_id}")
            continue
        module = graph.MODULE_MAP[drug.module_id]
        if drug.target_node not in module.node_map:
            reasons.append(f"drug_target_unknown:{drug.canonical_id}")
        elif not module.node_map[drug.target_node].drug_target_eligible:
            reasons.append(f"drug_target_not_eligible:{drug.canonical_id}")
        log_parameter = f"drug_log_potency_{_drug_parameter_token(drug.canonical_id)}"
        if log_parameter not in PARAMETER_MAP:
            reasons.append(f"drug_potency_parameter_unknown:{drug.canonical_id}")
    if graph.audit_module_set(graph.MODULE_SET).enabled_crosstalk_ids:
        reasons.append("crosstalk_enabled")
    return tuple(sorted(set(reasons)))


_REGISTRY_CLOSURE = validate_registry_closure()
if _REGISTRY_CLOSURE:  # pragma: no cover - import-time invariant
    _wrong(
        "E-MAP-001",
        "registry/closure",
        "a closed parameter/input/drug registry",
        list(_REGISTRY_CLOSURE),
    )


# ---------------------------------------------------------------------------
# Freeze bundle (graph_hash + evidence_hash + parameter_mask + mapping_hash +
# split_hash, design §3.3)


@dataclass(frozen=True)
class FreezeBundle:
    """One frozen set of hashes checked by every gate/fit/inference call."""

    schema: str
    version: str
    graph_hash: str
    evidence_hash: str
    parameter_mask: str
    mapping_hash: str
    split_hash: str
    freeze_hash: str

    def __post_init__(self) -> None:
        if self.schema != FREEZE_SCHEMA:
            _wrong("E-SCHEMA-001", "freeze/schema", FREEZE_SCHEMA, self.schema)
        _text(self.version, "freeze/version")
        for name in ("graph_hash", "evidence_hash", "parameter_mask", "mapping_hash", "split_hash", "freeze_hash"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _SHA256.fullmatch(value):
                _wrong(
                    "E-REF-001",
                    f"freeze/{name}",
                    "a lowercase hexadecimal SHA-256 digest",
                    value,
                )

    def _hash_payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "version": self.version,
            "graph_hash": self.graph_hash,
            "evidence_hash": self.evidence_hash,
            "parameter_mask": self.parameter_mask,
            "mapping_hash": self.mapping_hash,
            "split_hash": self.split_hash,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._hash_payload()
        payload["freeze_hash"] = self.freeze_hash
        return payload


def freeze_bundle(split_hash: str) -> FreezeBundle:
    """Freeze the declared graph/evidence/parameter/mapping hashes with a split.

    ``split_hash`` belongs to the O-1 data/split package; O-2 never invents it.
    """

    if not isinstance(split_hash, str) or not _SHA256.fullmatch(split_hash):
        _wrong(
            "E-REF-001",
            "freeze/split_hash",
            "a lowercase hexadecimal SHA-256 split digest from the O-1 split manifest",
            split_hash,
        )
    payload = {
        "schema": FREEZE_SCHEMA,
        "version": REGISTRY_VERSION,
        "graph_hash": graph.MODULE_SET.graph_hash,
        "evidence_hash": graph.MODULE_SET.evidence_hash,
        "parameter_mask": PARAMETER_REGISTRY.mask_hash,
        "mapping_hash": MAPPING_HASH,
        "split_hash": split_hash,
    }
    return FreezeBundle(
        schema=FREEZE_SCHEMA,
        version=REGISTRY_VERSION,
        graph_hash=payload["graph_hash"],
        evidence_hash=payload["evidence_hash"],
        parameter_mask=payload["parameter_mask"],
        mapping_hash=payload["mapping_hash"],
        split_hash=split_hash,
        freeze_hash=stable_digest(payload),
    )


def verify_freeze(bundle: FreezeBundle) -> tuple[str, ...]:
    """Return mismatch reason codes for one freeze bundle (empty means frozen)."""

    if not isinstance(bundle, FreezeBundle):
        return ("freeze_mismatch",)
    reasons: list[str] = []
    if bundle.graph_hash != graph.MODULE_SET.graph_hash:
        reasons.append("freeze_mismatch")
    if bundle.evidence_hash != graph.MODULE_SET.evidence_hash:
        reasons.append("freeze_mismatch")
    if bundle.parameter_mask != PARAMETER_REGISTRY.mask_hash:
        reasons.append("freeze_mismatch")
    if bundle.mapping_hash != MAPPING_HASH:
        reasons.append("freeze_mismatch")
    expected = stable_digest(bundle._hash_payload())
    if bundle.freeze_hash != expected:
        reasons.append("freeze_mismatch")
    return tuple(reasons)


# ---------------------------------------------------------------------------
# Completeness gate


@dataclass(frozen=True)
class AdmissionDecision:
    """One per-drug (and per-profile) completeness decision.

    ``topology_only=True`` means no sensitivity value may be produced: the
    drug is UNADJUDICATED or a required path/input failed.
    """

    drug_id: str
    cell_line_id: str | None
    status: str
    module_id: str | None
    target_node: str | None
    reasons: tuple[str, ...]
    readout_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    imputed_inputs: tuple[str, ...]
    zero_dose_consistent: bool
    topology_only: bool

    def __post_init__(self) -> None:
        _text(self.drug_id, "decision/drug_id", pattern=_CANONICAL_DRUG)
        if self.cell_line_id is not None:
            _text(self.cell_line_id, "decision/cell_line_id", pattern=_CELL_LINE_ID)
        if self.status not in ADMISSION_STATUSES:
            _wrong("E-SCHEMA-001", "decision/status", sorted(ADMISSION_STATUSES), self.status)
        if self.status == "ADMITTED":
            if self.reasons:
                _wrong("E-SCHEMA-001", "decision/reasons", "no reasons for an admitted drug", self.reasons)
            if self.topology_only:
                _wrong("E-SCHEMA-001", "decision/topology_only", False, self.topology_only)
        else:
            if not self.reasons:
                _wrong("E-SCHEMA-001", "decision/reasons", "a non-empty reason tuple", self.reasons)
            if not self.topology_only:
                _wrong(
                    "E-EVIDENCE-001",
                    "decision/topology_only",
                    True,
                    self.topology_only,
                    remedy="A failed gate may only produce a topology audit, never a tentative sensitivity value.",
                )
        if self.status == "UNADJUDICATED":
            unknown = set(self.reasons) - UNADJUDICATED_REASONS
            if unknown:
                _wrong("E-SCHEMA-001", "decision/reasons", sorted(UNADJUDICATED_REASONS), sorted(unknown))
        if self.status == "REFUSED":
            unknown = set(self.reasons) - REFUSAL_REASONS
            if unknown:
                _wrong("E-SCHEMA-001", "decision/reasons", sorted(REFUSAL_REASONS), sorted(unknown))
        _boolean(self.zero_dose_consistent, "decision/zero_dose_consistent")
        _boolean(self.topology_only, "decision/topology_only")

    def to_dict(self) -> dict[str, Any]:
        return {
            "drug_id": self.drug_id,
            "cell_line_id": self.cell_line_id,
            "status": self.status,
            "module_id": self.module_id,
            "target_node": self.target_node,
            "reasons": list(self.reasons),
            "readout_ids": list(self.readout_ids),
            "evidence_ids": list(self.evidence_ids),
            "imputed_inputs": list(self.imputed_inputs),
            "zero_dose_consistent": self.zero_dose_consistent,
            "topology_only": self.topology_only,
        }


def _zero_dose_consistent() -> bool:
    if graph.drug_occupancy(0.0, log_potency_uM=0.0) != 0.0:
        return False
    if graph.apply_inhibitory_perturbation(0.37, 0.0) != 0.37:
        return False
    if graph.apply_poison_perturbation(0.37, 0.0) != 0.0:
        return False
    for module in graph.MODULE_SET.modules:
        for edge in module.edges:
            if graph.edge_contribution(edge, 0.0) != 0.0:
                return False
    return True


def _gather_closure(
    module: graph.ModuleGraph, readout_ids: Sequence[str]
) -> tuple[tuple[str, ...], tuple[graph.EdgeSpec, ...], tuple[graph.NodeSpec, ...]]:
    nodes = module.upstream_of_readouts(readout_ids, active_only=True)
    node_set = set(nodes)
    edges = tuple(
        edge
        for edge in module.active_edges()
        if edge.source in node_set and edge.target in node_set
    )
    node_specs = tuple(module.node_map[node] for node in nodes)
    return nodes, edges, node_specs


def audit_drug(
    drug: DrugSpec | str,
    *,
    profile: CellLineInputProfile | None = None,
    module_set: graph.ModuleSet = graph.MODULE_SET,
    parameters: ParameterRegistry = PARAMETER_REGISTRY,
    input_mappings: Mapping[str, CellInputMapping] = INPUT_MAPPING_MAP,
    freeze: FreezeBundle | None = None,
    require_verified_evidence: bool = False,
) -> AdmissionDecision:
    """Run the completeness gate for one drug (optionally one cell profile).

    ``UNADJUDICATED`` drugs return a topology-only decision with the declared
    reasons.  Adjudicated drugs are REFUSED when any active path is unclosed, a
    parameter/evidence/cell input is untraceable, a gating input is missing in
    the supplied profile, the perturbation placement conflicts with the class,
    verified evidence is required but unavailable, or the freeze bundle does
    not match the declared hashes.
    """

    spec = DRUG_MAP.get(drug) if isinstance(drug, str) else drug
    if spec is None:
        _wrong("E-MAP-001", "gate/drug", "a declared drug", drug)
    assert spec is not None
    zero_ok = _zero_dose_consistent()
    if not spec.is_adjudicated:
        return AdmissionDecision(
            drug_id=spec.canonical_id,
            cell_line_id=None if profile is None else profile.cell_line_id,
            status="UNADJUDICATED",
            module_id=spec.module_id,
            target_node=spec.target_node,
            reasons=spec.reasons,
            readout_ids=(),
            evidence_ids=(spec.evidence_id,),
            imputed_inputs=(),
            zero_dose_consistent=zero_ok,
            topology_only=True,
        )
    reasons: list[str] = []
    module = module_set.module_map.get(spec.module_id or "")
    if module is None:
        reasons.append("unknown_module")
        return AdmissionDecision(
            drug_id=spec.canonical_id,
            cell_line_id=None if profile is None else profile.cell_line_id,
            status="REFUSED",
            module_id=spec.module_id,
            target_node=spec.target_node,
            reasons=tuple(reasons),
            readout_ids=(),
            evidence_ids=(spec.evidence_id,),
            imputed_inputs=(),
            zero_dose_consistent=zero_ok,
            topology_only=True,
        )
    target_node = spec.target_node or ""
    if target_node not in module.node_map:
        reasons.append("unknown_target_node")
    else:
        if not module.node_map[target_node].drug_target_eligible:
            reasons.append("target_not_drug_eligible")
    if spec.action not in DRUG_ACTIONS:
        reasons.append("action_sign_conflict")
    class_spec = DRUG_CLASS_MAP.get(spec.drug_class or "")
    if class_spec is not None:
        if spec.action != class_spec.action:
            reasons.append("action_sign_conflict")
        target_state = (
            module.node_map[target_node].molecular_state
            if target_node in module.node_map
            else None
        )
        if spec.action == "poison" and target_state != "poison_complex_occupancy":
            reasons.append("action_sign_conflict")
        if spec.action != "poison" and target_state == "poison_complex_occupancy":
            reasons.append("action_sign_conflict")
    module_audit = graph.audit_module(module)
    if not module_audit.ok:
        reasons.append("module_graph_invalid")
    readouts = module.readouts_reached(target_node) if target_node in module.node_map else ()
    if not readouts:
        reasons.append("target_unreachable_readout")
    nodes, edges, node_specs = _gather_closure(module, readouts)
    evidence_ids: list[str] = [spec.evidence_id]
    imputed_inputs: list[str] = []
    if EVIDENCE_INDEX.get(spec.evidence_id) is None:
        reasons.append("missing_verified_evidence")
    for node in node_specs:
        scale = parameters.by_name(node.scale_parameter) if node.scale_parameter in parameters.names else None
        if scale is None:
            reasons.append("unknown_parameter")
        elif not scale.is_fixed:
            reasons.append("parameter_status_invalid")
        if node.threshold_parameter is not None:
            threshold = (
                parameters.by_name(node.threshold_parameter)
                if node.threshold_parameter in parameters.names
                else None
            )
            if threshold is None:
                reasons.append("unknown_parameter")
            elif not threshold.is_fixed:
                reasons.append("parameter_status_invalid")
        for item in node.inputs:
            if item.kind != "cell":
                continue
            mapping = input_mappings.get(item.ref)
            if mapping is None:
                reasons.append("missing_cell_input_mapping")
                continue
            if profile is None:
                continue
            value = profile.values.get(item.ref)
            if value is None:
                if mapping.gating:
                    reasons.append("missing_gating_input")
                else:
                    imputed_inputs.append(item.ref)
    for edge in edges:
        weight = parameters.by_name(edge.weight_parameter) if edge.weight_parameter in parameters.names else None
        if weight is None:
            reasons.append("unknown_parameter")
            continue
        if weight.is_fit and weight.bounds is None:
            reasons.append("missing_parameter_bounds")
        if weight.is_derived:
            reasons.append("parameter_status_invalid")
        evidence_ids.append(edge.evidence_id)
        record = EVIDENCE_INDEX.get(edge.evidence_id)
        if record is None:
            reasons.append("missing_verified_evidence")
        elif require_verified_evidence and not record.verified:
            reasons.append("missing_verified_evidence")
    drug_evidence = EVIDENCE_INDEX.get(spec.evidence_id)
    if require_verified_evidence and (drug_evidence is None or not drug_evidence.verified):
        reasons.append("missing_verified_evidence")
    log_parameter = f"drug_log_potency_{_drug_parameter_token(spec.canonical_id)}"
    potency = parameters.by_name(log_parameter) if log_parameter in parameters.names else None
    if potency is None:
        reasons.append("unknown_parameter")
    elif not potency.is_fit or potency.bounds is None:
        reasons.append("parameter_status_invalid")
    if spec.black_box:
        reasons.append("black_box_forbidden")
    if not zero_ok:
        reasons.append("zero_dose_not_vehicle_consistent")
    if freeze is not None:
        reasons.extend(verify_freeze(freeze))
    ordered: list[str] = []
    for reason in reasons:
        if reason not in ordered:
            ordered.append(reason)
    if ordered:
        return AdmissionDecision(
            drug_id=spec.canonical_id,
            cell_line_id=None if profile is None else profile.cell_line_id,
            status="REFUSED",
            module_id=spec.module_id,
            target_node=spec.target_node,
            reasons=tuple(ordered),
            readout_ids=tuple(readouts),
            evidence_ids=tuple(dict.fromkeys(evidence_ids)),
            imputed_inputs=tuple(imputed_inputs),
            zero_dose_consistent=zero_ok,
            topology_only=True,
        )
    return AdmissionDecision(
        drug_id=spec.canonical_id,
        cell_line_id=None if profile is None else profile.cell_line_id,
        status="ADMITTED",
        module_id=spec.module_id,
        target_node=spec.target_node,
        reasons=(),
        readout_ids=tuple(readouts),
        evidence_ids=tuple(dict.fromkeys(evidence_ids)),
        imputed_inputs=tuple(imputed_inputs),
        zero_dose_consistent=zero_ok,
        topology_only=False,
    )


@dataclass(frozen=True)
class CompletenessReport:
    """The O-2 completeness gate report over the frozen declarations."""

    schema: str
    version: str
    graph_hash: str
    evidence_hash: str
    parameter_mask: str
    mapping_hash: str
    module_audits: tuple[graph.ModuleAudit, ...]
    decisions: tuple[AdmissionDecision, ...]
    closed_crosstalk_ids: tuple[str, ...]
    enabled_crosstalk_ids: tuple[str, ...]
    structural_reasons: tuple[str, ...]
    split_hash: str = ""

    def __post_init__(self) -> None:
        if self.schema != COMPLETENESS_SCHEMA:
            _wrong("E-SCHEMA-001", "report/schema", COMPLETENESS_SCHEMA, self.schema)
        _text(self.version, "report/version")
        for name in ("graph_hash", "evidence_hash", "parameter_mask", "mapping_hash"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _SHA256.fullmatch(value):
                _wrong("E-REF-001", f"report/{name}", "a SHA-256 digest", value)
        if self.split_hash and not _SHA256.fullmatch(self.split_hash):
            _wrong("E-REF-001", "report/split_hash", "a SHA-256 digest or empty", self.split_hash)

    @property
    def ok(self) -> bool:
        return (
            not self.structural_reasons
            and all(audit.ok for audit in self.module_audits)
            and not self.enabled_crosstalk_ids
        )

    @property
    def admitted(self) -> tuple[AdmissionDecision, ...]:
        return tuple(decision for decision in self.decisions if decision.status == "ADMITTED")

    @property
    def refused(self) -> tuple[AdmissionDecision, ...]:
        return tuple(decision for decision in self.decisions if decision.status == "REFUSED")

    @property
    def unadjudicated(self) -> tuple[AdmissionDecision, ...]:
        return tuple(decision for decision in self.decisions if decision.status == "UNADJUDICATED")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "version": self.version,
            "graph_hash": self.graph_hash,
            "evidence_hash": self.evidence_hash,
            "parameter_mask": self.parameter_mask,
            "mapping_hash": self.mapping_hash,
            "split_hash": self.split_hash,
            "module_audits": [audit.to_dict() for audit in self.module_audits],
            "decisions": [decision.to_dict() for decision in self.decisions],
            "closed_crosstalk_ids": list(self.closed_crosstalk_ids),
            "enabled_crosstalk_ids": list(self.enabled_crosstalk_ids),
            "structural_reasons": list(self.structural_reasons),
            "ok": self.ok,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


def evaluate_gate(
    *,
    profiles: Sequence[CellLineInputProfile] | None = None,
    freeze: FreezeBundle | None = None,
    require_verified_evidence: bool = False,
) -> CompletenessReport:
    """Evaluate the full completeness gate over the frozen declaration set."""

    profile_list = FIXTURE_PROFILES if profiles is None else tuple(profiles)
    set_audit = graph.audit_module_set(graph.MODULE_SET)
    decisions: list[AdmissionDecision] = []
    for drug in DRUG_TABLE.drugs:
        if not drug.is_adjudicated:
            decisions.append(
                audit_drug(
                    drug,
                    module_set=graph.MODULE_SET,
                    freeze=freeze,
                    require_verified_evidence=require_verified_evidence,
                )
            )
            continue
        for profile in profile_list:
            decisions.append(
                audit_drug(
                    drug,
                    profile=profile,
                    module_set=graph.MODULE_SET,
                    freeze=freeze,
                    require_verified_evidence=require_verified_evidence,
                )
            )
    return CompletenessReport(
        schema=COMPLETENESS_SCHEMA,
        version=REGISTRY_VERSION,
        graph_hash=graph.MODULE_SET.graph_hash,
        evidence_hash=graph.MODULE_SET.evidence_hash,
        parameter_mask=PARAMETER_REGISTRY.mask_hash,
        mapping_hash=MAPPING_HASH,
        module_audits=set_audit.module_audits,
        decisions=tuple(decisions),
        closed_crosstalk_ids=set_audit.closed_crosstalk_ids,
        enabled_crosstalk_ids=set_audit.enabled_crosstalk_ids,
        structural_reasons=_REGISTRY_CLOSURE,
        split_hash="" if freeze is None else freeze.split_hash,
    )


# ---------------------------------------------------------------------------
# Committed self-authored fixture


FIXTURE_ID = "stage_o_graph_synthetic"
FIXTURE_VERSION = "1.0.0"
CREATED_AT = "2026-12-12"
FIXTURE_LICENSE_ID = "CC0-1.0"
FIXTURE_LICENSE_URI = "https://creativecommons.org/publicdomain/zero/1.0/"
FIXTURE_ATTRIBUTION = (
    "Self-authored deterministic synthetic Stage O-2 module-graph, parameter, "
    "input and drug-adjudication fixture. No DepMap, PRISM or Reactome data "
    "bytes are included; Reactome identifiers are the design's entry "
    "locators, gene/drug identifiers are public nomenclature only and the "
    "cell lines/drugs are synthetic."
)
FIXTURE_MANIFEST_NAME = "manifest.json"

_MEMBER_SCHEMAS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "module_graphs.json": ("module_graph_set", graph.MODULE_SET_SCHEMA),
        "parameters.json": ("parameter_registry", PARAMETER_REGISTRY_SCHEMA),
        "inputs.json": ("cell_input_mapping", CELL_INPUT_MAPPING_SCHEMA),
        "drugs.json": ("drug_mapping", DRUG_MAPPING_SCHEMA),
        "README.md": ("documentation", "text/markdown"),
    }
)
_FIXTURE_MANIFEST_KEYS = frozenset(
    {
        "schema",
        "fixture_id",
        "fixture_version",
        "created_at",
        "license",
        "license_uri",
        "attribution",
        "data_provenance",
        "network_used",
        "real_data",
        "semantics",
        "counts",
        "files",
        "content_digest",
    }
)
_MANIFEST_FILE_KEYS = frozenset({"path", "role", "schema", "bytes", "sha256"})

_FIXTURE_README = """# Stage O-2 synthetic module-graph fixture (CC0-1.0)

This directory is a **self-authored deterministic fixture**, not a data extract.

- It freezes the four Stage O module graphs (ERK/MAPK reusing the six-node /
  six-edge Stage N-1 structure, PI3K/AKT, CDK4/6-RB1 and DNA-damage/apoptosis),
  the parameter registry (fixed/fit/derived), the cell-line input mapping, the
  synthetic cell-line profiles and the drug MOA/target adjudication table.
- No DepMap, CCLE, PRISM or Reactome file bytes are included or redistributed.
  Reactome identifiers are the design document's entry locators; the fixture
  declares them as unresolved design pointers, not as a resolved catalog claim.
- All cell-line identifiers (`ACH-9xxxxx`) and drug identifiers (`SYN-...`,
  `BRD-K9xxxxxx`) are synthetic. No real PRISM row is cut or relabelled.
- Everything is decided offline: `network_used=false`, no response column is
  read, no scale is re-estimated and no parameter is fitted here.
- `UNADJUDICATED` drugs are kept in the table with explicit reason codes so the
  exclusion is auditable; they never produce a sensitivity value.
- The manifest pins each member's bytes and SHA-256 plus the declared counts.
  Regenerating the fixture requires re-pinning the digests in
  `tests/test_stage_o_graph.py` in the same change.
"""


def _fixture_counts() -> dict[str, int]:
    return {
        "modules": len(graph.MODULE_SET.modules),
        "nodes": graph.MODULE_SET.node_count,
        "edges": graph.MODULE_SET.edge_count,
        "evidence_records": len(graph.EVIDENCE_RECORDS),
        "parameters": len(PARAMETER_REGISTRY.parameters),
        "fixed_parameters": len(PARAMETER_REGISTRY.fixed_parameters),
        "fit_parameters": len(PARAMETER_REGISTRY.fit_parameters),
        "derived_parameters": len(PARAMETER_REGISTRY.derived_parameters),
        "cell_input_mappings": len(INPUT_MAPPINGS),
        "cell_input_profiles": len(FIXTURE_PROFILES),
        "drugs": len(DRUG_TABLE.drugs),
        "adjudicated_drugs": len(DRUG_TABLE.adjudicated),
        "unadjudicated_drugs": len(DRUG_TABLE.unadjudicated),
        "crosstalk_candidates": len(graph.CROSSTALK_CANDIDATES),
        "closed_crosstalk": len(graph.MODULE_SET.closed_crosstalk),
        "enabled_crosstalk": len(graph.MODULE_SET.enabled_crosstalk),
    }


def _fixture_member_payloads() -> dict[str, bytes]:
    payloads: dict[str, bytes] = {}
    payloads["module_graphs.json"] = _json_bytes(graph.MODULE_SET.to_dict())
    payloads["parameters.json"] = _json_bytes(PARAMETER_REGISTRY.to_dict())
    payloads["inputs.json"] = _json_bytes(
        {
            "schema": CELL_INPUT_MAPPING_SCHEMA,
            "version": REGISTRY_VERSION,
            "admissible_dose_interval_uM": list(ADMISSIBLE_DOSE_INTERVAL_UM),
            "mappings": [mapping.to_dict() for mapping in INPUT_MAPPINGS],
            "profiles": [profile.to_dict() for profile in FIXTURE_PROFILES],
            "cell_input_hash": CELL_INPUT_HASH,
        }
    )
    payloads["drugs.json"] = _json_bytes(DRUG_TABLE.to_dict())
    payloads["README.md"] = _FIXTURE_README.encode("utf-8")
    return payloads


def _fixture_member_bytes() -> dict[str, bytes]:
    payloads = _fixture_member_payloads()
    files: list[dict[str, Any]] = []
    for name, (role, schema) in _MEMBER_SCHEMAS.items():
        raw = payloads[name]
        files.append(
            {
                "path": name,
                "role": role,
                "schema": schema,
                "bytes": len(raw),
                "sha256": _sha256_bytes(raw),
            }
        )
    content_digest = stable_digest(
        {"files": {item["path"]: item["sha256"] for item in files}}
    )
    manifest = {
        "schema": FIXTURE_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "created_at": CREATED_AT,
        "license": FIXTURE_LICENSE_ID,
        "license_uri": FIXTURE_LICENSE_URI,
        "attribution": FIXTURE_ATTRIBUTION,
        "data_provenance": "self_authored_synthetic_no_real_data",
        "network_used": False,
        "real_data": False,
        "semantics": {
            "response_columns_read": False,
            "parameters_fitted": False,
            "scale_reestimated": False,
            "evidence_resolution": "unresolved_design_pointer",
            "black_box": False,
            "crosstalk_default_off": True,
            "synthetic_identifiers": True,
        },
        "counts": _fixture_counts(),
        "files": files,
        "content_digest": content_digest,
    }
    payloads[FIXTURE_MANIFEST_NAME] = _json_bytes(manifest)
    return payloads


def _fixture_counts_expected() -> dict[str, int]:
    return _fixture_counts()


def write_synthetic_fixture(target: str | Path, *, force: bool = False) -> Path:
    """Write the deterministic CC0 fixture; refuse a non-empty directory."""

    path = Path(target)
    if path.exists():
        if not path.is_dir():
            _wrong("E-SCHEMA-001", "fixture/target", "a directory path", str(path))
        if any(path.iterdir()) and not force:
            _wrong(
                "E-SCHEMA-001",
                "fixture/target",
                "an empty directory or force=True",
                "a non-empty directory",
                remedy="Refusing to overwrite a fixture directory without force=True.",
            )
    path.mkdir(parents=True, exist_ok=True)
    for name, raw in _fixture_member_bytes().items():
        (path / name).write_bytes(raw)
    return path


@dataclass(frozen=True)
class FixtureSnapshot:
    """Loaded frozen fixture identity plus the declared in-code snapshots."""

    schema: str
    fixture_id: str
    fixture_version: str
    manifest_digest: str
    content_digest: str
    counts: Mapping[str, int]
    module_set_digest: str
    graph_hash: str
    evidence_hash: str
    parameter_mask: str
    mapping_hash: str
    profiles: tuple[CellLineInputProfile, ...]
    drug_count: int
    adjudicated_count: int
    unadjudicated_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "fixture_id": self.fixture_id,
            "fixture_version": self.fixture_version,
            "manifest_digest": self.manifest_digest,
            "content_digest": self.content_digest,
            "counts": dict(self.counts),
            "module_set_digest": self.module_set_digest,
            "graph_hash": self.graph_hash,
            "evidence_hash": self.evidence_hash,
            "parameter_mask": self.parameter_mask,
            "mapping_hash": self.mapping_hash,
            "profiles": [profile.to_dict() for profile in self.profiles],
            "drug_count": self.drug_count,
            "adjudicated_count": self.adjudicated_count,
            "unadjudicated_count": self.unadjudicated_count,
        }


def load_fixture(
    root: str | Path = FIXTURE_DIR, *, expected_digest: str | None = None
) -> FixtureSnapshot:
    """Verify and load the committed fixture; never parses a response column.

    The frozen declarations are code-level; the fixture is their deterministic
    projection.  The loader validates the manifest schema/flags, every member's
    byte length and SHA-256, the declared counts, the content digest and that
    each committed member equals the declared projection.  Any drift raises a
    contract error instead of silently loading a different graph.
    """

    path = Path(root)
    manifest_path = path / FIXTURE_MANIFEST_NAME
    if not manifest_path.is_file():
        _wrong("E-REF-001", "fixture/manifest", "a committed manifest.json", str(manifest_path))
    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest.decode("utf-8"))
    if not isinstance(manifest, dict):
        _wrong("E-SCHEMA-001", "fixture/manifest", "a JSON object", type(manifest).__name__)
    if set(manifest) != _FIXTURE_MANIFEST_KEYS:
        _wrong(
            "E-SCHEMA-001",
            "fixture/manifest",
            sorted(_FIXTURE_MANIFEST_KEYS),
            sorted(manifest),
        )
    if manifest["schema"] != FIXTURE_SCHEMA:
        _wrong("E-SCHEMA-001", "fixture/manifest/schema", FIXTURE_SCHEMA, manifest["schema"])
    if manifest["fixture_id"] != FIXTURE_ID:
        _wrong("E-SCHEMA-001", "fixture/manifest/fixture_id", FIXTURE_ID, manifest["fixture_id"])
    if manifest["fixture_version"] != FIXTURE_VERSION:
        _wrong("E-SCHEMA-001", "fixture/manifest/fixture_version", FIXTURE_VERSION, manifest["fixture_version"])
    if not _DATE.fullmatch(str(manifest["created_at"])):
        _wrong("E-SCHEMA-001", "fixture/manifest/created_at", "YYYY-MM-DD", manifest["created_at"])
    if manifest["license"] != FIXTURE_LICENSE_ID or manifest["license_uri"] != FIXTURE_LICENSE_URI:
        _wrong("E-SCHEMA-001", "fixture/manifest/license", FIXTURE_LICENSE_ID, manifest["license"])
    if manifest["network_used"] is not False:
        _wrong("E-SCHEMA-001", "fixture/manifest/network_used", False, manifest["network_used"])
    if manifest["real_data"] is not False:
        _wrong("E-SCHEMA-001", "fixture/manifest/real_data", False, manifest["real_data"])
    if manifest["counts"] != _fixture_counts_expected():
        _wrong(
            "E-REF-001",
            "fixture/manifest/counts",
            _fixture_counts_expected(),
            manifest["counts"],
            remedy="A declared structure changed without regenerating the fixture.",
        )
    if not isinstance(manifest["files"], list) or len(manifest["files"]) != len(_MEMBER_SCHEMAS):
        _wrong("E-SCHEMA-001", "fixture/manifest/files", f"{len(_MEMBER_SCHEMAS)} members", manifest["files"])
    declared_files: dict[str, dict[str, Any]] = {}
    for member in manifest["files"]:
        if not isinstance(member, dict) or set(member) != _MANIFEST_FILE_KEYS:
            _wrong("E-SCHEMA-001", "fixture/manifest/files", sorted(_MANIFEST_FILE_KEYS), member)
        name = member["path"]
        if name not in _MEMBER_SCHEMAS:
            _wrong("E-SCHEMA-001", "fixture/manifest/files/path", sorted(_MEMBER_SCHEMAS), name)
        if name in declared_files:
            _wrong("E-MAP-001", "fixture/manifest/files", "unique member paths", name)
        role, schema = _MEMBER_SCHEMAS[name]
        if member["role"] != role or member["schema"] != schema:
            _wrong("E-SCHEMA-001", f"fixture/manifest/files/{name}", (role, schema), (member["role"], member["schema"]))
        file_path = path / name
        if not file_path.is_file():
            _wrong("E-REF-001", f"fixture/{name}", "a committed member file", str(file_path))
        raw = file_path.read_bytes()
        if len(raw) != member["bytes"]:
            _wrong("E-REF-001", f"fixture/{name}/bytes", member["bytes"], len(raw))
        digest = _sha256_bytes(raw)
        if digest != member["sha256"]:
            _wrong("E-REF-001", f"fixture/{name}/sha256", member["sha256"], digest)
        declared_files[name] = member
    content_digest = stable_digest(
        {"files": {name: member["sha256"] for name, member in declared_files.items()}}
    )
    if content_digest != manifest["content_digest"]:
        _wrong("E-REF-001", "fixture/manifest/content_digest", content_digest, manifest["content_digest"])
    if expected_digest is not None:
        if not isinstance(expected_digest, str) or not _SHA256.fullmatch(expected_digest):
            _wrong("E-REF-001", "fixture/expected_digest", "a SHA-256 digest", expected_digest)
        if expected_digest != content_digest:
            _wrong("E-REF-001", "fixture/expected_digest", expected_digest, content_digest)
    declared_projection = _fixture_member_bytes()
    for name in _MEMBER_SCHEMAS:
        observed = (path / name).read_bytes()
        if observed != declared_projection[name]:
            _wrong(
                "E-REF-001",
                f"fixture/{name}",
                "the declared projection bytes",
                _sha256_bytes(observed),
                remedy="The committed fixture and the declared structures drifted apart.",
            )
    counts = manifest["counts"]
    return FixtureSnapshot(
        schema=SNAPSHOT_SCHEMA,
        fixture_id=manifest["fixture_id"],
        fixture_version=manifest["fixture_version"],
        manifest_digest=_sha256_bytes(raw_manifest),
        content_digest=content_digest,
        counts=dict(counts),
        module_set_digest=graph.MODULE_SET.digest,
        graph_hash=graph.MODULE_SET.graph_hash,
        evidence_hash=graph.MODULE_SET.evidence_hash,
        parameter_mask=PARAMETER_REGISTRY.mask_hash,
        mapping_hash=MAPPING_HASH,
        profiles=FIXTURE_PROFILES,
        drug_count=len(DRUG_TABLE.drugs),
        adjudicated_count=len(DRUG_TABLE.adjudicated),
        unadjudicated_count=len(DRUG_TABLE.unadjudicated),
    )


__all__ = [
    "PARAMETER_REGISTRY_SCHEMA",
    "CELL_INPUT_MAPPING_SCHEMA",
    "DRUG_MAPPING_SCHEMA",
    "FREEZE_SCHEMA",
    "COMPLETENESS_SCHEMA",
    "FIXTURE_SCHEMA",
    "SNAPSHOT_SCHEMA",
    "REGISTRY_VERSION",
    "PARAMETER_STATUSES",
    "PARAMETER_ROLES",
    "PARAMETER_UNITS",
    "ROLE_UNITS",
    "SOURCE_KINDS",
    "FEATURE_TRANSFORMS",
    "DATASET_COLUMNS",
    "MISSING_POLICIES",
    "SELECTIVITIES",
    "DRUG_ACTIONS",
    "ADMISSION_STATUSES",
    "ADMISSIBLE_DOSE_INTERVAL_UM",
    "UNADJUDICATED_REASONS",
    "REFUSAL_REASONS",
    "FORBIDDEN_CLAIMS",
    "ParameterSource",
    "ParameterSpec",
    "ParameterRegistry",
    "CellInputMapping",
    "CellLineInputProfile",
    "DrugAnnotation",
    "DrugClassSpec",
    "DrugSpec",
    "DrugMappingTable",
    "DRUG_CLASS_SPECS",
    "DRUG_CLASS_MAP",
    "MOA_TOKENS",
    "adjudicate",
    "DRUG_ANNOTATIONS",
    "DRUG_TABLE",
    "DRUG_MAP",
    "EVIDENCE_INDEX",
    "PARAMETER_REGISTRY",
    "PARAMETER_MAP",
    "INPUT_MAPPINGS",
    "INPUT_MAPPING_MAP",
    "CELL_INPUT_HASH",
    "MAPPING_HASH",
    "FIXTURE_PROFILES",
    "PROFILE_MAP",
    "validate_registry_closure",
    "FreezeBundle",
    "freeze_bundle",
    "verify_freeze",
    "AdmissionDecision",
    "audit_drug",
    "CompletenessReport",
    "evaluate_gate",
    "FIXTURE_ID",
    "FIXTURE_VERSION",
    "CREATED_AT",
    "FIXTURE_LICENSE_ID",
    "FIXTURE_LICENSE_URI",
    "FIXTURE_ATTRIBUTION",
    "FIXTURE_MANIFEST_NAME",
    "FIXTURE_DIR",
    "FixtureSnapshot",
    "write_synthetic_fixture",
    "load_fixture",
]
