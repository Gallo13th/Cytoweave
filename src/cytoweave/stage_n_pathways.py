"""Stage N-1 ERK/MAPK pathway module, parameter registry and cell-line features.

Design authority: ``docs/design/stage-n-erk-mechanistic.md`` §2 (nodes, edges,
negative feedback, parameter classes) and §3 (declared steady-state activity
link).  Data audit: ``docs/reports/stage-n-n0-data-audit.md`` §3-§5 (only
end-point dose response, so no time-resolved ODE claim).

This module is a **structure and feature layer**, not a model-fitting layer:

* the ERK module is frozen in code: nodes ``EGFR``, ``RAS_GTP``, ``RAF``,
  ``MEK``, ``ERK``, ``DUSP6``; activation edges
  ``EGFR -> RAS_GTP -> RAF -> MEK -> ERK -> DUSP6`` plus the negative feedback
  edge ``DUSP6 -| ERK``.  Direction/feedback are structural declarations, not
  fitted parameters;
* the parameter registry declares every parameter with name, unit, role,
  fixed-vs-fit status, bounds and provenance.  Parameters that PRISM/DepMap
  cannot identify from end-point dose response stay **fit parameters** (owned by
  N-2); the only fixed parameters are declared first-version link choices
  (``b_BRAF_z = 0`` and unit sigmoid slope).  **No citation is fabricated**:
  every N-1 provenance is a design/fit declaration and the optional citation
  slot is empty until a value is verified against a real source;
* cell-line inputs are constrained to the declared molecular features: hotspot
  calls for ``BRAF``/``KRAS``/``NRAS`` from a frozen hotspot registry, cohort
  z-scores for the seven declared expression genes, and optional gene-level
  copy number.  Nothing per cell line is ever fitted;
* ``pathway_activity`` evaluates the design §3 declared link with **global**
  coefficients only and records every contribution and every missing
  expression term it imputed as zero;
* scope markers are explicit: ``steady_state_auc_link=True``,
  ``time_resolved=False``, ``black_box=False``, plus no per-cell free
  parameters and no causal/clinical/absolute-concentration claims.

The committed fixture ``tests/fixtures/stage_n_data/pathways`` is entirely
self-authored deterministic CC0 data (no DepMap/PRISM bytes); the optional
real-data path is N-2/N-3 work.  Every loader is offline: nothing here imports
a network module or writes to a source directory.

Fixed public API: :data:`PATHWAY_MODULE`, :data:`PARAMETER_REGISTRY`,
:class:`CellLineFeatures`, :func:`build_cell_line_features`,
:func:`pathway_activity`, :func:`auc_link`, the fixture loaders
(:func:`load_feature_fixture`, :func:`load_fixture_snapshot`) and the
deterministic writer :func:`write_synthetic_fixture`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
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


# ---------------------------------------------------------------------------
# Schema identity and scope vocabulary

PATHWAY_MODULE_SCHEMA = "cytoweave.stage_n.pathway_module/v1"
PARAMETER_REGISTRY_SCHEMA = "cytoweave.stage_n.parameter_registry/v1"
FEATURE_DATASET_SCHEMA = "cytoweave.stage_n.cell_line_features/v1"
FIXTURE_SCHEMA = "cytoweave.stage_n.pathways_fixture/v1"
SNAPSHOT_SCHEMA = "cytoweave.stage_n.pathway_snapshot/v1"

MODULE_ID = "erk_mapk_cascade"
MODULE_LABEL = "ERK/MAPK signalling module (EGFR-RAS-RAF-MEK-ERK with DUSP6 feedback)"
MODULE_VERSION = "1.0.0"

#: Canonical node order of the ERK module.
NODE_IDS: tuple[str, ...] = ("EGFR", "RAS_GTP", "RAF", "MEK", "ERK", "DUSP6")

#: Node kinds and roles accepted by :class:`PathwayNode`.
NODE_KINDS = frozenset({"protein", "gtpase", "kinase", "phosphatase"})
NODE_ROLES = frozenset({"receptor", "small_gtpase", "kinase", "phosphatase"})

#: Edge effects and their required signs.
EDGE_EFFECTS = frozenset({"activation", "inhibition", "transcriptional_induction"})
EFFECT_SIGNS: Mapping[str, int] = MappingProxyType(
    {
        "activation": 1,
        "transcriptional_induction": 1,
        "inhibition": -1,
    }
)

#: Declared molecular inputs of the first-version activity link.
HOTSPOT_GENES: tuple[str, ...] = ("BRAF", "KRAS", "NRAS")
EXPRESSION_GENES: tuple[str, ...] = (
    "EGFR",
    "BRAF",
    "RAF1",
    "MAP2K1",
    "MAPK1",
    "MAPK3",
    "DUSP6",
)
#: Design §3 first-version activity link uses these expression z-scores only.
ACTIVITY_EXPRESSION_GENES: tuple[str, ...] = (
    "EGFR",
    "RAF1",
    "MAP2K1",
    "MAPK1",
    "MAPK3",
    "DUSP6",
)
#: Optional copy-number features are carried, but are not in the v1 link.
COPY_NUMBER_GENES: tuple[str, ...] = EXPRESSION_GENES

#: Declared mutation-absence semantics: absence of a mutation record means the
#: cell line was not called mutated, never "missing value".
MUTATION_ABSENCE_SEMANTICS = "not_called_mutated"

#: Declared z-score rule: population standard deviation over the declared
#: cohort, missing values excluded, zero-variance genes report a missing z.
ZSCORE_RULE = "cohort_population_std_ddof0"
ZSCORE_ZERO_VARIANCE_POLICY = "missing_z"

#: Prohibited claim categories for the whole module.
FORBIDDEN_CLAIMS = frozenset(
    {
        "time_resolved_dynamics",
        "causal_effect",
        "clinical_benefit",
        "absolute_concentration",
        "black_box_prediction",
    }
)

#: Declared downstream AUC link parameters (N-2 fits them; N-1 declares the link).
AUC_LINK_FORMULA = "sigmoid(drug_offset + log(activity) - drug_log_potency)"

#: The optional fixture example is a declared illustration, never a fit result.
EXAMPLE_COEFFICIENT_PROVENANCE = "fixture_example_declared_not_fitted"

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "stage_n_data"
FIXTURE_DIR = FIXTURE_ROOT / "pathways"


# ---------------------------------------------------------------------------
# Strict-schema helpers (the emitted codes/paths stay owned by this module)

_IDENTIFIER = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,63}$")
_NODE_ID = re.compile(r"^[A-Z][A-Z0-9_]*$")
_GENE = re.compile(r"^[A-Z][A-Z0-9-]{0,15}$")
_CELL_LINE_ID = re.compile(r"^ACH-[0-9]{6}$")
_PARAMETER_NAME = re.compile(r"^[a-z][A-Za-z0-9_]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_FLOAT_TEXT = re.compile(r"^-?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?$")
_CITATION = re.compile(r"^(?:PMID:[1-9][0-9]{6,8}|DOI:10\.[0-9]{4,9}/\S+)$")
_MISSING_TOKENS = frozenset({"NA"})
_TRUE_TOKENS = frozenset({"true"})
_FALSE_TOKENS = frozenset({"false"})

_FAIL = partial(contract_fail, stage="schema", object_ref=("stage_n_pathways",))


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


def _text_or_missing(value: Any, path: str, *, expected: str = "a string or NA") -> str | None:
    if value is None or value in _MISSING_TOKENS:
        return None
    if not isinstance(value, str) or not value:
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


def _number_or_none(value: Any, path: str) -> float | None:
    if value is None:
        return None
    return _number(value, path)


def _float_token(token: str, path: str) -> float | None:
    if token in _MISSING_TOKENS:
        return None
    if not isinstance(token, str) or not _FLOAT_TEXT.fullmatch(token):
        _wrong(
            "E-NUM-001",
            path,
            "a finite decimal number or the missing token NA",
            token,
            remedy="Missing values stay NA; they are never zero-filled.",
        )
    value = float(token)
    if not math.isfinite(value):
        _wrong("E-NUM-001", path, "a finite decimal number", token)
    return value


def _bool_token(token: str, path: str) -> bool:
    if token in _TRUE_TOKENS:
        return True
    if token in _FALSE_TOKENS:
        return False
    _wrong("E-SCHEMA-001", path, "'true' or 'false'", token)


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _wrong("E-SCHEMA-001", path, "an integer", value)
    if value < minimum:
        _wrong("E-SCHEMA-001", path, f"an integer >= {minimum}", value)
    return value


def _sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        _wrong("E-SCHEMA-001", path, "a lowercase hexadecimal SHA-256 digest", value)
    return value


def _frozen(values: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({key: values[key] for key in values})


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_path(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _format_float(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("cannot format a non-finite fixture value")
    if value == 0.0:
        value = 0.0
    return f"{value:.6f}"


# ---------------------------------------------------------------------------
# Parameter provenance, specs and registry


@dataclass(frozen=True)
class ParameterProvenance:
    """Where a declared parameter comes from.

    ``kind`` is restricted to declared structural/design choices, fit
    specifications and literature values.  A literature value requires a
    machine-checkable citation *and* ``verified=True``; N-1 deliberately carries
    no literature values, so no citation can be fabricated.
    """

    kind: str
    reference: str
    verified: bool = False
    citation: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in PROVENANCE_KINDS:
            _wrong("E-SCHEMA-001", "provenance/kind", sorted(PROVENANCE_KINDS), self.kind)
        _text(self.reference, "provenance/reference")
        _boolean(self.verified, "provenance/verified")
        if self.citation is not None:
            _text(
                self.citation,
                "provenance/citation",
                pattern=_CITATION,
                expected="a verifiable PMID:... or DOI:10.... citation",
            )
            if self.verified is not True:
                _wrong(
                    "E-SCHEMA-001",
                    "provenance/verified",
                    True,
                    self.verified,
                    remedy="A citation is admitted only with verified=True.",
                )
            if self.kind != "literature_value":
                _wrong(
                    "E-SCHEMA-001",
                    "provenance/kind",
                    "literature_value",
                    self.kind,
                    remedy="Only a literature value may carry a citation.",
                )
        if self.kind == "literature_value" and self.citation is None:
            _wrong(
                "E-SCHEMA-001",
                "provenance/citation",
                "a verified citation for a literature value",
                None,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "reference": self.reference,
            "verified": self.verified,
            "citation": self.citation,
        }


PROVENANCE_KINDS = frozenset(
    {"structural_declaration", "design_declaration", "fit_specification", "literature_value"}
)

PARAMETER_ROLES = frozenset(
    {
        "kinetic",
        "feedback",
        "activity_coefficient",
        "drug_potency",
        "drug_efficacy",
        "auc_link",
    }
)
PARAMETER_UNITS = frozenset(
    {"1/min", "log_activity_units", "log10(M)", "dimensionless"}
)
ROLE_UNITS: Mapping[str, str] = MappingProxyType(
    {
        "kinetic": "1/min",
        "feedback": "1/min",
        "activity_coefficient": "log_activity_units",
        "drug_potency": "log10(M)",
        "drug_efficacy": "log_activity_units",
        "auc_link": "dimensionless",
    }
)


@dataclass(frozen=True)
class ParameterSpec:
    """One declared parameter: unit, role, fixed-vs-fit status and provenance."""

    name: str
    unit: str
    role: str
    fixed: bool
    default_value: float | None
    bounds: tuple[float, float] | None
    provenance: ParameterProvenance

    def __post_init__(self) -> None:
        _text(self.name, "parameter/name", pattern=_PARAMETER_NAME)
        if self.role not in PARAMETER_ROLES:
            _wrong("E-SCHEMA-001", f"{self.name}/role", sorted(PARAMETER_ROLES), self.role)
        if self.unit not in PARAMETER_UNITS:
            _wrong("E-UNIT-001", f"{self.name}/unit", sorted(PARAMETER_UNITS), self.unit)
        expected_unit = ROLE_UNITS[self.role]
        if self.unit != expected_unit:
            _wrong(
                "E-UNIT-001",
                f"{self.name}/unit",
                expected_unit,
                self.unit,
                remedy=f"Role {self.role!r} fixes the declared unit.",
            )
        _boolean(self.fixed, f"{self.name}/fixed")
        if not isinstance(self.provenance, ParameterProvenance):
            _wrong(
                "E-SCHEMA-001",
                f"{self.name}/provenance",
                "a ParameterProvenance",
                type(self.provenance).__name__,
            )
        if self.fixed:
            if self.default_value is None:
                _wrong(
                    "E-SCHEMA-001",
                    f"{self.name}/default_value",
                    "a declared value for a fixed parameter",
                    None,
                )
            if self.bounds is not None:
                _wrong(
                    "E-SCHEMA-001",
                    f"{self.name}/bounds",
                    "no bounds for a fixed parameter",
                    self.bounds,
                )
            if self.provenance.kind not in {
                "structural_declaration",
                "design_declaration",
                "literature_value",
            }:
                _wrong(
                    "E-SCHEMA-001",
                    f"{self.name}/provenance/kind",
                    "a declared provenance for a fixed parameter",
                    self.provenance.kind,
                )
            _number(self.default_value, f"{self.name}/default_value")
        else:
            if self.default_value is not None:
                _wrong(
                    "E-SCHEMA-001",
                    f"{self.name}/default_value",
                    "no default for a fit parameter",
                    self.default_value,
                    remedy="Fit parameters are estimated by N-2; a default would be a fabrication.",
                )
            if self.bounds is None:
                _wrong(
                    "E-SCHEMA-001",
                    f"{self.name}/bounds",
                    "declared (lower, upper) bounds for a fit parameter",
                    None,
                )
            if self.provenance.kind != "fit_specification":
                _wrong(
                    "E-SCHEMA-001",
                    f"{self.name}/provenance/kind",
                    "fit_specification",
                    self.provenance.kind,
                )
        if self.bounds is not None:
            if not isinstance(self.bounds, tuple) or len(self.bounds) != 2:
                _wrong("E-SCHEMA-001", f"{self.name}/bounds", "(lower, upper)", self.bounds)
            lower, upper = self.bounds
            lower = _number(lower, f"{self.name}/bounds/lower")
            upper = _number(upper, f"{self.name}/bounds/upper")
            if not lower < upper:
                _wrong(
                    "E-SCHEMA-001",
                    f"{self.name}/bounds",
                    "lower < upper",
                    (lower, upper),
                )
            object.__setattr__(self, "bounds", (lower, upper))

    @property
    def is_fit(self) -> bool:
        return not self.fixed

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "unit": self.unit,
            "role": self.role,
            "fixed": self.fixed,
            "default_value": self.default_value,
            "bounds": None if self.bounds is None else list(self.bounds),
            "provenance": self.provenance.to_dict(),
        }


@dataclass(frozen=True)
class ParameterRegistry:
    """Frozen, ordered parameter registry; names are unique."""

    schema: str
    version: str
    parameters: tuple[ParameterSpec, ...]

    def __post_init__(self) -> None:
        if self.schema != PARAMETER_REGISTRY_SCHEMA:
            _wrong("E-SCHEMA-001", "registry/schema", PARAMETER_REGISTRY_SCHEMA, self.schema)
        _text(self.version, "registry/version")
        if not isinstance(self.parameters, tuple) or not self.parameters:
            _wrong("E-SCHEMA-001", "registry/parameters", "a non-empty tuple", self.parameters)
        names: list[str] = []
        for spec in self.parameters:
            if not isinstance(spec, ParameterSpec):
                _wrong(
                    "E-SCHEMA-001",
                    "registry/parameters",
                    "ParameterSpec instances",
                    type(spec).__name__,
                )
            names.append(spec.name)
        if len(set(names)) != len(names):
            _wrong(
                "E-MAP-001",
                "registry/parameters",
                "unique parameter names",
                names,
            )
        if not any(spec.is_fit for spec in self.parameters):
            _wrong("E-SCHEMA-001", "registry/parameters", "at least one fit parameter", 0)
        if not any(spec.fixed for spec in self.parameters):
            _wrong("E-SCHEMA-001", "registry/parameters", "at least one fixed parameter", 0)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.parameters)

    @property
    def fit_parameters(self) -> tuple[ParameterSpec, ...]:
        return tuple(spec for spec in self.parameters if spec.is_fit)

    @property
    def fixed_parameters(self) -> tuple[ParameterSpec, ...]:
        return tuple(spec for spec in self.parameters if spec.fixed)

    def by_name(self, name: str) -> ParameterSpec:
        for spec in self.parameters:
            if spec.name == name:
                return spec
        _wrong(
            "E-MAP-001",
            f"registry/{name}",
            "a declared parameter name",
            name,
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


# Parameter identity maps used by the declared activity link (design §3).
INTERCEPT_PARAMETER = "b_intercept"
MUTATION_COEFFICIENT_PARAMETERS: Mapping[str, str] = MappingProxyType(
    {
        "BRAF": "b_BRAF_mut",
        "KRAS": "b_KRAS_mut",
        "NRAS": "b_NRAS_mut",
    }
)
EXPRESSION_COEFFICIENT_PARAMETERS: Mapping[str, str] = MappingProxyType(
    {
        "EGFR": "b_EGFR_z",
        "BRAF": "b_BRAF_z",
        "RAF1": "b_RAF1_z",
        "MAP2K1": "b_MAP2K1_z",
        "MAPK1": "b_MAPK1_z",
        "MAPK3": "b_MAPK3_z",
        "DUSP6": "b_DUSP6_z",
    }
)
KINETIC_PARAMETERS: tuple[str, ...] = (
    "k_egfr_ras",
    "k_ras_raf",
    "k_raf_mek",
    "k_mek_erk",
    "k_erk_dusp6",
)
FEEDBACK_PARAMETER = "k_dusp6_erk"
DRUG_OFFSET_PARAMETER = "drug_offset_a"
DRUG_POTENCY_PARAMETER = "drug_log_potency"
AUC_LINK_SLOPE_PARAMETER = "auc_link_slope"
#: All activity coefficients, in declaration order (intercept, mutation, z).
ACTIVITY_COEFFICIENT_PARAMETERS: tuple[str, ...] = (
    INTERCEPT_PARAMETER,
    *MUTATION_COEFFICIENT_PARAMETERS.values(),
    *EXPRESSION_COEFFICIENT_PARAMETERS.values(),
)

_DESIGN_REFERENCE = "docs/design/stage-n-erk-mechanistic.md"
_FIT_REFERENCE = (
    "docs/design/stage-n-erk-mechanistic.md §2-§3; effective parameter fitted by "
    "Stage N-2 from end-point dose response; no verified literature value in N-1"
)


def _fit(
    name: str,
    role: str,
    unit: str,
    bounds: tuple[float, float],
) -> ParameterSpec:
    return ParameterSpec(
        name=name,
        unit=unit,
        role=role,
        fixed=False,
        default_value=None,
        bounds=bounds,
        provenance=ParameterProvenance(
            kind="fit_specification",
            reference=_FIT_REFERENCE,
        ),
    )


def _fixed(
    name: str,
    role: str,
    unit: str,
    value: float,
    *,
    reference: str,
) -> ParameterSpec:
    return ParameterSpec(
        name=name,
        unit=unit,
        role=role,
        fixed=True,
        default_value=value,
        bounds=None,
        provenance=ParameterProvenance(
            kind="design_declaration",
            reference=reference,
        ),
    )


def _build_registry() -> ParameterRegistry:
    parameters: list[ParameterSpec] = []
    for name in KINETIC_PARAMETERS:
        parameters.append(_fit(name, "kinetic", "1/min", (0.0, 100.0)))
    parameters.append(_fit(FEEDBACK_PARAMETER, "feedback", "1/min", (0.0, 100.0)))
    parameters.append(_fit(INTERCEPT_PARAMETER, "activity_coefficient", "log_activity_units", (-10.0, 10.0)))
    for gene in HOTSPOT_GENES:
        parameters.append(
            _fit(
                MUTATION_COEFFICIENT_PARAMETERS[gene],
                "activity_coefficient",
                "log_activity_units",
                (-10.0, 10.0),
            )
        )
    for gene in ACTIVITY_EXPRESSION_GENES:
        parameters.append(
            _fit(
                EXPRESSION_COEFFICIENT_PARAMETERS[gene],
                "activity_coefficient",
                "log_activity_units",
                (-10.0, 10.0),
            )
        )
    parameters.append(
        _fixed(
            EXPRESSION_COEFFICIENT_PARAMETERS["BRAF"],
            "activity_coefficient",
            "log_activity_units",
            0.0,
            reference=(
                f"{_DESIGN_REFERENCE} §3: the first-version activity link carries "
                "BRAF expression z but excludes it (fixed coefficient 0); N-2 may "
                "release it only with a new declared scope"
            ),
        )
    )
    parameters.append(_fit(DRUG_OFFSET_PARAMETER, "drug_efficacy", "log_activity_units", (-10.0, 10.0)))
    parameters.append(_fit(DRUG_POTENCY_PARAMETER, "drug_potency", "log10(M)", (-12.0, 0.0)))
    parameters.append(
        _fixed(
            AUC_LINK_SLOPE_PARAMETER,
            "auc_link",
            "dimensionless",
            1.0,
            reference=(
                f"{_DESIGN_REFERENCE} §3: declared sigmoid link uses a unit slope in "
                "the first version; no Hill-slope claim is made"
            ),
        )
    )
    return ParameterRegistry(
        schema=PARAMETER_REGISTRY_SCHEMA,
        version="1.0.0",
        parameters=tuple(parameters),
    )


PARAMETER_REGISTRY = _build_registry()


# ---------------------------------------------------------------------------
# Frozen pathway structure


@dataclass(frozen=True)
class PathwayNode:
    """One molecular node of the ERK module."""

    node_id: str
    label: str
    entity_kind: str
    role: str
    member_genes: tuple[str, ...]
    description: str

    def __post_init__(self) -> None:
        _text(self.node_id, "node/node_id", pattern=_NODE_ID)
        _text(self.label, "node/label")
        if self.entity_kind not in NODE_KINDS:
            _wrong("E-SCHEMA-001", f"{self.node_id}/entity_kind", sorted(NODE_KINDS), self.entity_kind)
        if self.role not in NODE_ROLES:
            _wrong("E-SCHEMA-001", f"{self.node_id}/role", sorted(NODE_ROLES), self.role)
        if not isinstance(self.member_genes, tuple) or not self.member_genes:
            _wrong("E-SCHEMA-001", f"{self.node_id}/member_genes", "a non-empty tuple", self.member_genes)
        for gene in self.member_genes:
            _text(gene, f"{self.node_id}/member_genes", pattern=_GENE)
        if tuple(sorted(self.member_genes)) != self.member_genes:
            _wrong(
                "E-SCHEMA-001",
                f"{self.node_id}/member_genes",
                "member genes in ascending order",
                self.member_genes,
            )
        if len(set(self.member_genes)) != len(self.member_genes):
            _wrong("E-MAP-001", f"{self.node_id}/member_genes", "unique genes", self.member_genes)
        _text(self.description, f"{self.node_id}/description")

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "label": self.label,
            "entity_kind": self.entity_kind,
            "role": self.role,
            "member_genes": list(self.member_genes),
            "description": self.description,
        }


@dataclass(frozen=True)
class PathwayEdge:
    """One directed edge; ``sign`` is +1 for activation and -1 for inhibition."""

    edge_id: str
    source: str
    target: str
    sign: int
    effect: str
    is_feedback: bool
    mechanism: str
    evidence: str

    def __post_init__(self) -> None:
        _text(self.edge_id, "edge/edge_id", pattern=_NODE_ID)
        _text(self.source, f"{self.edge_id}/source", pattern=_NODE_ID)
        _text(self.target, f"{self.edge_id}/target", pattern=_NODE_ID)
        if self.source == self.target:
            _wrong("E-SCHEMA-001", f"{self.edge_id}/target", "a node different from source", self.target)
        if isinstance(self.sign, bool) or self.sign not in (1, -1):
            _wrong("E-SCHEMA-001", f"{self.edge_id}/sign", [1, -1], self.sign)
        if self.effect not in EDGE_EFFECTS:
            _wrong("E-SCHEMA-001", f"{self.edge_id}/effect", sorted(EDGE_EFFECTS), self.effect)
        expected_sign = EFFECT_SIGNS[self.effect]
        if self.sign != expected_sign:
            _wrong(
                "E-SCHEMA-001",
                f"{self.edge_id}/sign",
                expected_sign,
                self.sign,
                remedy=f"Effect {self.effect!r} fixes the declared sign.",
            )
        _boolean(self.is_feedback, f"{self.edge_id}/is_feedback")
        if self.is_feedback and self.sign != -1:
            _wrong(
                "E-SCHEMA-001",
                f"{self.edge_id}/sign",
                -1,
                self.sign,
                remedy="This module declares only negative feedback edges.",
            )
        _text(self.mechanism, f"{self.edge_id}/mechanism")
        _text(self.evidence, f"{self.edge_id}/evidence")

    @property
    def is_activation(self) -> bool:
        return self.sign > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source": self.source,
            "target": self.target,
            "sign": self.sign,
            "effect": self.effect,
            "is_feedback": self.is_feedback,
            "mechanism": self.mechanism,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class PathwayScope:
    """Declared claim boundary of the Stage N-1 pathway module.

    The three design-mandated markers are ``steady_state_auc_link=True``,
    ``time_resolved=False`` and ``black_box=False``.  Every other field is a
    declaration that is also enforced: no per-cell free parameters, no causal,
    clinical or absolute-concentration claim, and copy number is carried but not
    used by the first-version link.
    """

    steady_state_auc_link: bool = True
    time_resolved: bool = False
    black_box: bool = False
    per_cell_line_free_parameters: bool = False
    uses_copy_number: bool = False
    causal_claims: bool = False
    clinical_claims: bool = False
    absolute_concentration_claims: bool = False

    def __post_init__(self) -> None:
        for name in (
            "steady_state_auc_link",
            "time_resolved",
            "black_box",
            "per_cell_line_free_parameters",
            "uses_copy_number",
            "causal_claims",
            "clinical_claims",
            "absolute_concentration_claims",
        ):
            _boolean(getattr(self, name), f"scope/{name}")
        required = {
            "steady_state_auc_link": True,
            "time_resolved": False,
            "black_box": False,
            "per_cell_line_free_parameters": False,
            "uses_copy_number": False,
            "causal_claims": False,
            "clinical_claims": False,
            "absolute_concentration_claims": False,
        }
        for name, expected in required.items():
            actual = getattr(self, name)
            if actual is not expected:
                _wrong(
                    "E-EVIDENCE-001",
                    f"scope/{name}",
                    expected,
                    actual,
                    remedy="Stage N-1 declares a fixed scope; widening it needs a new design.",
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "steady_state_auc_link": self.steady_state_auc_link,
            "time_resolved": self.time_resolved,
            "black_box": self.black_box,
            "per_cell_line_free_parameters": self.per_cell_line_free_parameters,
            "uses_copy_number": self.uses_copy_number,
            "causal_claims": self.causal_claims,
            "clinical_claims": self.clinical_claims,
            "absolute_concentration_claims": self.absolute_concentration_claims,
        }


#: Edge specifications pinned by the design §2 ERK module.
ERK_EDGE_SPECIFICATIONS: tuple[tuple[str, str, str, int, str, bool], ...] = (
    ("EGFR_ACTIVATES_RAS_GTP", "EGFR", "RAS_GTP", 1, "activation", False),
    ("RAS_GTP_ACTIVATES_RAF", "RAS_GTP", "RAF", 1, "activation", False),
    ("RAF_ACTIVATES_MEK", "RAF", "MEK", 1, "activation", False),
    ("MEK_ACTIVATES_ERK", "MEK", "ERK", 1, "activation", False),
    ("ERK_INDUCES_DUSP6", "ERK", "DUSP6", 1, "transcriptional_induction", False),
    ("DUSP6_INHIBITS_ERK", "DUSP6", "ERK", -1, "inhibition", True),
)


@dataclass(frozen=True)
class PathwayModule:
    """Frozen ERK module: nodes, directed edges, scope and parameter registry."""

    schema: str
    module_id: str
    label: str
    version: str
    nodes: tuple[PathwayNode, ...]
    edges: tuple[PathwayEdge, ...]
    scope: PathwayScope
    parameter_registry: ParameterRegistry

    def __post_init__(self) -> None:
        if self.schema != PATHWAY_MODULE_SCHEMA:
            _wrong("E-SCHEMA-001", "module/schema", PATHWAY_MODULE_SCHEMA, self.schema)
        _text(self.module_id, "module/module_id", pattern=_IDENTIFIER)
        _text(self.label, "module/label")
        _text(self.version, "module/version")
        if not isinstance(self.nodes, tuple) or not self.nodes:
            _wrong("E-SCHEMA-001", "module/nodes", "a non-empty tuple", self.nodes)
        if not isinstance(self.edges, tuple) or not self.edges:
            _wrong("E-SCHEMA-001", "module/edges", "a non-empty tuple", self.edges)
        if not isinstance(self.scope, PathwayScope):
            _wrong("E-SCHEMA-001", "module/scope", "a PathwayScope", type(self.scope).__name__)
        if not isinstance(self.parameter_registry, ParameterRegistry):
            _wrong(
                "E-SCHEMA-001",
                "module/parameter_registry",
                "a ParameterRegistry",
                type(self.parameter_registry).__name__,
            )
        node_ids = [node.node_id for node in self.nodes]
        if len(set(node_ids)) != len(node_ids):
            _wrong("E-MAP-001", "module/nodes", "unique node ids", node_ids)
        known = set(node_ids)
        edge_ids: list[str] = []
        pairs: list[tuple[str, str]] = []
        for edge in self.edges:
            if not isinstance(edge, PathwayEdge):
                _wrong("E-SCHEMA-001", "module/edges", "PathwayEdge instances", type(edge).__name__)
            if edge.source not in known:
                _wrong("E-MAP-001", f"{edge.edge_id}/source", "a declared node", edge.source)
            if edge.target not in known:
                _wrong("E-MAP-001", f"{edge.edge_id}/target", "a declared node", edge.target)
            edge_ids.append(edge.edge_id)
            pairs.append((edge.source, edge.target))
        if len(set(edge_ids)) != len(edge_ids):
            _wrong("E-MAP-001", "module/edges", "unique edge ids", edge_ids)
        if len(set(pairs)) != len(pairs):
            _wrong("E-MAP-001", "module/edges", "unique directed node pairs", pairs)
        if not any(edge.is_feedback for edge in self.edges):
            _wrong(
                "E-SCHEMA-001",
                "module/edges",
                "at least one declared feedback edge",
                0,
            )
        positive_edges = tuple(edge for edge in self.edges if edge.is_activation)
        _topological_order(
            tuple(node.node_id for node in self.nodes),
            positive_edges,
            path="module/edges",
        )
        if self.module_id == MODULE_ID:
            self._validate_erk_structure()

    def _validate_erk_structure(self) -> None:
        declared_nodes = tuple(node.node_id for node in self.nodes)
        if declared_nodes != NODE_IDS:
            _wrong(
                "E-EVIDENCE-001",
                "module/nodes",
                list(NODE_IDS),
                list(declared_nodes),
                remedy="The design §2 ERK module node set is frozen.",
            )
        declared_edges = tuple(
            (edge.edge_id, edge.source, edge.target, edge.sign, edge.effect, edge.is_feedback)
            for edge in self.edges
        )
        if declared_edges != ERK_EDGE_SPECIFICATIONS:
            _wrong(
                "E-EVIDENCE-001",
                "module/edges",
                [list(spec) for spec in ERK_EDGE_SPECIFICATIONS],
                [list(spec) for spec in declared_edges],
                remedy="The design §2 ERK edges (activation + DUSP6 feedback) are frozen.",
            )

    @property
    def node_ids(self) -> tuple[str, ...]:
        return tuple(node.node_id for node in self.nodes)

    @property
    def node_map(self) -> Mapping[str, PathwayNode]:
        return MappingProxyType({node.node_id: node for node in self.nodes})

    @property
    def edge_map(self) -> Mapping[str, PathwayEdge]:
        return MappingProxyType({edge.edge_id: edge for edge in self.edges})

    @property
    def activation_edges(self) -> tuple[PathwayEdge, ...]:
        return tuple(edge for edge in self.edges if edge.is_activation)

    @property
    def feedback_edges(self) -> tuple[PathwayEdge, ...]:
        return tuple(edge for edge in self.edges if edge.is_feedback)

    def activation_order(self) -> tuple[str, ...]:
        """Return the activation backbone order (feedback edge excluded)."""

        return _topological_order(self.node_ids, self.activation_edges, path="module/edges")

    def downstream(
        self, node_id: str, *, include_feedback: bool = False
    ) -> tuple[str, ...]:
        """Return reachable downstream nodes in activation order."""

        if node_id not in self.node_map:
            _wrong("E-MAP-001", "module/downstream", "a declared node", node_id)
        edges = self.edges if include_feedback else self.activation_edges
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
        return tuple(item for item in self.activation_order() if item in reached)

    def upstream(
        self, node_id: str, *, include_feedback: bool = False
    ) -> tuple[str, ...]:
        """Return reachable upstream nodes in activation order."""

        if node_id not in self.node_map:
            _wrong("E-MAP-001", "module/upstream", "a declared node", node_id)
        edges = self.edges if include_feedback else self.activation_edges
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
        return tuple(item for item in self.activation_order() if item in reached)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "module_id": self.module_id,
            "label": self.label,
            "version": self.version,
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "scope": self.scope.to_dict(),
            "parameter_registry": self.parameter_registry.digest,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


def _topological_order(
    node_ids: tuple[str, ...], edges: tuple[PathwayEdge, ...], *, path: str
) -> tuple[str, ...]:
    """Deterministic Kahn topological sort; rejects an activation cycle."""

    indegree = {node_id: 0 for node_id in node_ids}
    adjacency: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    for edge in edges:
        adjacency[edge.source].append(edge.target)
        indegree[edge.target] += 1
    ready = sorted(node_id for node_id, degree in indegree.items() if degree == 0)
    order: list[str] = []
    while ready:
        current = ready.pop(0)
        order.append(current)
        for target in adjacency[current]:
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
        ready.sort()
    if len(order) != len(node_ids):
        _wrong(
            "E-SCHEMA-001",
            path,
            "an acyclic activation backbone",
            "a cycle among activation edges",
            remedy="Only the declared negative feedback edge may close a loop.",
        )
    return tuple(order)


def _build_erk_module() -> PathwayModule:
    nodes = (
        PathwayNode(
            node_id="EGFR",
            label="EGFR",
            entity_kind="protein",
            role="receptor",
            member_genes=("EGFR",),
            description="Receptor tyrosine kinase input of the module.",
        ),
        PathwayNode(
            node_id="RAS_GTP",
            label="RAS-GTP",
            entity_kind="gtpase",
            role="small_gtpase",
            member_genes=("KRAS", "NRAS"),
            description="Active GTP-bound RAS; HRAS is not mapped in the first version.",
        ),
        PathwayNode(
            node_id="RAF",
            label="RAF",
            entity_kind="kinase",
            role="kinase",
            member_genes=("BRAF", "RAF1"),
            description="RAF family kinase node.",
        ),
        PathwayNode(
            node_id="MEK",
            label="MEK",
            entity_kind="kinase",
            role="kinase",
            member_genes=("MAP2K1", "MAP2K2"),
            description="MEK1/MEK2 dual-specificity kinase node.",
        ),
        PathwayNode(
            node_id="ERK",
            label="ERK",
            entity_kind="kinase",
            role="kinase",
            member_genes=("MAPK1", "MAPK3"),
            description="ERK1/ERK2 terminal kinase node of the modelled module.",
        ),
        PathwayNode(
            node_id="DUSP6",
            label="DUSP6",
            entity_kind="phosphatase",
            role="phosphatase",
            member_genes=("DUSP6",),
            description="ERK-inducible dual-specificity phosphatase (negative feedback).",
        ),
    )
    evidence_text = "structural_declaration:docs/design/stage-n-erk-mechanistic.md §2"
    edges = (
        PathwayEdge(
            edge_id="EGFR_ACTIVATES_RAS_GTP",
            source="EGFR",
            target="RAS_GTP",
            sign=1,
            effect="activation",
            is_feedback=False,
            mechanism="EGFR signalling promotes RAS guanine-nucleotide exchange.",
            evidence=evidence_text,
        ),
        PathwayEdge(
            edge_id="RAS_GTP_ACTIVATES_RAF",
            source="RAS_GTP",
            target="RAF",
            sign=1,
            effect="activation",
            is_feedback=False,
            mechanism="RAS-GTP recruits and activates RAF.",
            evidence=evidence_text,
        ),
        PathwayEdge(
            edge_id="RAF_ACTIVATES_MEK",
            source="RAF",
            target="MEK",
            sign=1,
            effect="activation",
            is_feedback=False,
            mechanism="RAF phosphorylates and activates MEK.",
            evidence=evidence_text,
        ),
        PathwayEdge(
            edge_id="MEK_ACTIVATES_ERK",
            source="MEK",
            target="ERK",
            sign=1,
            effect="activation",
            is_feedback=False,
            mechanism="MEK phosphorylates and activates ERK.",
            evidence=evidence_text,
        ),
        PathwayEdge(
            edge_id="ERK_INDUCES_DUSP6",
            source="ERK",
            target="DUSP6",
            sign=1,
            effect="transcriptional_induction",
            is_feedback=False,
            mechanism="ERK activity induces DUSP6 expression.",
            evidence=evidence_text,
        ),
        PathwayEdge(
            edge_id="DUSP6_INHIBITS_ERK",
            source="DUSP6",
            target="ERK",
            sign=-1,
            effect="inhibition",
            is_feedback=True,
            mechanism="DUSP6 dephosphorylates and inactivates ERK (negative feedback).",
            evidence=evidence_text,
        ),
    )
    return PathwayModule(
        schema=PATHWAY_MODULE_SCHEMA,
        module_id=MODULE_ID,
        label=MODULE_LABEL,
        version=MODULE_VERSION,
        nodes=nodes,
        edges=edges,
        scope=PathwayScope(),
        parameter_registry=PARAMETER_REGISTRY,
    )


#: The frozen, authoritative ERK module of Stage N-1.
PATHWAY_MODULE = _build_erk_module()


# ---------------------------------------------------------------------------
# Declared steady-state activity link (design §3)


@dataclass(frozen=True)
class ActivityCoefficients:
    """Global activity-link coefficients (never per cell line).

    ``expression_effects`` includes all seven carried expression genes; the
    first-version design link fixes the ``BRAF`` expression coefficient at 0.0,
    so BRAF z is carried for N-2 sensitivity work but cannot enter the v1 link.
    """

    intercept: float
    mutation_effects: Mapping[str, float]
    expression_effects: Mapping[str, float]

    def __post_init__(self) -> None:
        _number(self.intercept, "coefficients/intercept")
        if not isinstance(self.mutation_effects, Mapping):
            _wrong(
                "E-SCHEMA-001",
                "coefficients/mutation_effects",
                "a mapping gene -> coefficient",
                type(self.mutation_effects).__name__,
            )
        if not isinstance(self.expression_effects, Mapping):
            _wrong(
                "E-SCHEMA-001",
                "coefficients/expression_effects",
                "a mapping gene -> coefficient",
                type(self.expression_effects).__name__,
            )
        expected_mutation = set(HOTSPOT_GENES)
        if set(self.mutation_effects) != expected_mutation:
            _wrong(
                "E-MAP-001",
                "coefficients/mutation_effects",
                sorted(expected_mutation),
                sorted(self.mutation_effects),
            )
        expected_expression = set(EXPRESSION_GENES)
        if set(self.expression_effects) != expected_expression:
            _wrong(
                "E-MAP-001",
                "coefficients/expression_effects",
                sorted(expected_expression),
                sorted(self.expression_effects),
            )
        mutation_values: dict[str, float] = {}
        for gene in HOTSPOT_GENES:
            mutation_values[gene] = _number(
                self.mutation_effects[gene], f"coefficients/mutation_effects/{gene}"
            )
        expression_values: dict[str, float] = {}
        for gene in EXPRESSION_GENES:
            expression_values[gene] = _number(
                self.expression_effects[gene], f"coefficients/expression_effects/{gene}"
            )
        if expression_values["BRAF"] != 0.0:
            _wrong(
                "E-EVIDENCE-001",
                "coefficients/expression_effects/BRAF",
                0.0,
                expression_values["BRAF"],
                remedy=(
                    "The design §3 first-version link excludes BRAF expression z; "
                    "nonzero BRAF z would need a new declared scope."
                ),
            )
        object.__setattr__(self, "mutation_effects", _frozen(mutation_values))
        object.__setattr__(self, "expression_effects", _frozen(expression_values))

    def to_dict(self) -> dict[str, Any]:
        return {
            "intercept": self.intercept,
            "mutation_effects": dict(self.mutation_effects),
            "expression_effects": dict(self.expression_effects),
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def flat(self) -> Mapping[str, float]:
        """Return the parameter-name view declared by the registry."""

        values: dict[str, float] = {INTERCEPT_PARAMETER: self.intercept}
        for gene in HOTSPOT_GENES:
            values[MUTATION_COEFFICIENT_PARAMETERS[gene]] = self.mutation_effects[gene]
        for gene in EXPRESSION_GENES:
            values[EXPRESSION_COEFFICIENT_PARAMETERS[gene]] = self.expression_effects[gene]
        return MappingProxyType(values)


#: Declared fixture example coefficients (illustration only, never a fit result).
EXAMPLE_ACTIVITY_COEFFICIENTS = ActivityCoefficients(
    intercept=0.0,
    mutation_effects={"BRAF": 1.5, "KRAS": 1.0, "NRAS": 0.75},
    expression_effects={
        "EGFR": 0.25,
        "BRAF": 0.0,
        "RAF1": 0.2,
        "MAP2K1": 0.15,
        "MAPK1": 0.1,
        "MAPK3": 0.05,
        "DUSP6": -0.3,
    },
)


@dataclass(frozen=True)
class ActivityContribution:
    """One auditable term of the declared activity link."""

    parameter: str
    feature_kind: str
    feature: str
    feature_value: float
    contribution: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter": self.parameter,
            "feature_kind": self.feature_kind,
            "feature": self.feature,
            "feature_value": self.feature_value,
            "contribution": self.contribution,
        }


@dataclass(frozen=True)
class PathwayActivity:
    """Declared steady-state pathway activity for one cell line."""

    depmap_id: str
    log_activity: float
    activity: float
    contributions: tuple[ActivityContribution, ...]
    imputed_expression: tuple[str, ...]

    def __post_init__(self) -> None:
        _text(self.depmap_id, "activity/depmap_id", pattern=_CELL_LINE_ID)
        _number(self.log_activity, "activity/log_activity")
        _number(self.activity, "activity/activity")
        if self.activity <= 0.0:
            _wrong("E-NUM-001", "activity/activity", "a positive activity", self.activity)
        if not isinstance(self.contributions, tuple) or not self.contributions:
            _wrong("E-SCHEMA-001", "activity/contributions", "a non-empty tuple", self.contributions)
        if not isinstance(self.imputed_expression, tuple):
            _wrong(
                "E-SCHEMA-001",
                "activity/imputed_expression",
                "a tuple of gene symbols",
                type(self.imputed_expression).__name__,
            )
        if set(self.imputed_expression) - set(EXPRESSION_GENES):
            _wrong(
                "E-MAP-001",
                "activity/imputed_expression",
                sorted(EXPRESSION_GENES),
                sorted(self.imputed_expression),
            )

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "depmap_id": self.depmap_id,
            "log_activity": self.log_activity,
            "activity": self.activity,
            "contributions": [item.to_dict() for item in self.contributions],
            "imputed_expression": list(self.imputed_expression),
        }


# ---------------------------------------------------------------------------
# Cell-line molecular inputs and features


@dataclass(frozen=True)
class CellLineProfile:
    """A cell-line identifier and its declared context."""

    depmap_id: str
    ccle_name: str
    tissue: str
    lineage: str

    def __post_init__(self) -> None:
        _text(self.depmap_id, "cell_line/depmap_id", pattern=_CELL_LINE_ID)
        _text(self.ccle_name, "cell_line/ccle_name")
        _text(self.tissue, "cell_line/tissue")
        _text(self.lineage, "cell_line/lineage")

    def to_dict(self) -> dict[str, Any]:
        return {
            "depmap_id": self.depmap_id,
            "ccle_name": self.ccle_name,
            "tissue": self.tissue,
            "lineage": self.lineage,
        }


def parse_protein_change(protein_change: str) -> tuple[str, int, str] | None:
    """Return ``(ref_aa, codon, alt_aa)`` for a missense change, else ``None``.

    Accepts the DepMap-style ``p.V600E`` and the bare ``V600E`` spelling.  Only
    single amino-acid substitutions are hotspot-relevant.
    """

    if not isinstance(protein_change, str):
        return None
    text = protein_change.strip()
    if text.startswith("p."):
        text = text[2:]
    match = re.fullmatch(r"([A-Z])([0-9]{1,4})([A-Z])", text)
    if match is None:
        return None
    return match.group(1), int(match.group(2)), match.group(3)


#: Frozen hotspot registry (codons plus explicitly enumerated variants).
HOTSPOT_CODONS: Mapping[str, tuple[int, ...]] = MappingProxyType(
    {
        "BRAF": (600,),
        "KRAS": (12, 13, 61, 117, 146),
        "NRAS": (12, 13, 61, 117, 146),
    }
)
HOTSPOT_VARIANTS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "BRAF": ("G469A", "G469V", "K601E"),
        "KRAS": (),
        "NRAS": (),
    }
)


def is_hotspot_variant(gene: str, protein_change: str) -> bool:
    """Declared hotspot call: codon rule plus enumerated variants.

    Unknown genes, non-substitution changes and unparsable strings are not
    hotspots.  The registry is frozen so the same mutation maps identically in
    every fold and every run.
    """

    if gene not in HOTSPOT_GENES:
        return False
    parsed = parse_protein_change(protein_change)
    if parsed is None:
        return False
    ref_aa, codon, alt_aa = parsed
    if codon in HOTSPOT_CODONS[gene]:
        return True
    normalized = f"{ref_aa}{codon}{alt_aa}"
    return normalized in HOTSPOT_VARIANTS[gene]


@dataclass(frozen=True)
class MutationRecord:
    """One declared mutation row; hotspot status is cross-checked against the registry."""

    cell_line: str
    gene: str
    protein_change: str
    variant_classification: str
    declared_hotspot: bool | None = None

    def __post_init__(self) -> None:
        _text(self.cell_line, "mutation/cell_line", pattern=_CELL_LINE_ID)
        _text(self.gene, "mutation/gene", pattern=_GENE)
        _text(self.protein_change, "mutation/protein_change")
        _text(self.variant_classification, "mutation/variant_classification")
        if self.declared_hotspot is not None:
            _boolean(self.declared_hotspot, "mutation/declared_hotspot")
            computed = is_hotspot_variant(self.gene, self.protein_change)
            if self.declared_hotspot is not computed:
                _wrong(
                    "E-EVIDENCE-001",
                    "mutation/declared_hotspot",
                    computed,
                    self.declared_hotspot,
                    remedy="A declared hotspot call must match the frozen hotspot registry.",
                )

    @property
    def is_hotspot(self) -> bool:
        return is_hotspot_variant(self.gene, self.protein_change)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_line": self.cell_line,
            "gene": self.gene,
            "protein_change": self.protein_change,
            "variant_classification": self.variant_classification,
            "hotspot": self.is_hotspot,
        }


@dataclass(frozen=True)
class ExpressionRecord:
    """One log2 expression observation; ``None`` is an explicit missing value."""

    cell_line: str
    gene: str
    log2_expression: float | None

    def __post_init__(self) -> None:
        _text(self.cell_line, "expression/cell_line", pattern=_CELL_LINE_ID)
        if self.gene not in EXPRESSION_GENES:
            _wrong(
                "E-MAP-001",
                "expression/gene",
                list(EXPRESSION_GENES),
                self.gene,
                remedy="Only declared expression features are admitted.",
            )
        _number_or_none(self.log2_expression, "expression/log2_expression")

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_line": self.cell_line,
            "gene": self.gene,
            "log2_expression": self.log2_expression,
        }


@dataclass(frozen=True)
class CopyNumberRecord:
    """One optional gene-level copy-number observation (carried, not in v1 link)."""

    cell_line: str
    gene: str
    copy_number: float | None

    def __post_init__(self) -> None:
        _text(self.cell_line, "copy_number/cell_line", pattern=_CELL_LINE_ID)
        if self.gene not in COPY_NUMBER_GENES:
            _wrong(
                "E-MAP-001",
                "copy_number/gene",
                list(COPY_NUMBER_GENES),
                self.gene,
            )
        _number_or_none(self.copy_number, "copy_number/copy_number")


@dataclass(frozen=True)
class CellLineFeatures:
    """Frozen molecular inputs of one cell line for the declared activity link."""

    depmap_id: str
    hotspot_variants: Mapping[str, tuple[str, ...]]
    expression_z: Mapping[str, float | None]
    copy_number: Mapping[str, float | None]

    def __post_init__(self) -> None:
        _text(self.depmap_id, "features/depmap_id", pattern=_CELL_LINE_ID)
        if not isinstance(self.hotspot_variants, Mapping):
            _wrong(
                "E-SCHEMA-001",
                "features/hotspot_variants",
                "a mapping gene -> hotspot variants",
                type(self.hotspot_variants).__name__,
            )
        unknown = set(self.hotspot_variants) - set(HOTSPOT_GENES)
        if unknown:
            _wrong(
                "E-MAP-001",
                "features/hotspot_variants",
                sorted(HOTSPOT_GENES),
                sorted(unknown),
            )
        hotspot: dict[str, tuple[str, ...]] = {}
        for gene in HOTSPOT_GENES:
            variants = self.hotspot_variants.get(gene, ())
            if not isinstance(variants, tuple) or not variants:
                if gene in self.hotspot_variants:
                    _wrong(
                        "E-SCHEMA-001",
                        f"features/hotspot_variants/{gene}",
                        "a non-empty tuple of hotspot protein changes",
                        variants,
                    )
                continue
            for variant in variants:
                _text(variant, f"features/hotspot_variants/{gene}")
                if not is_hotspot_variant(gene, variant):
                    _wrong(
                        "E-EVIDENCE-001",
                        f"features/hotspot_variants/{gene}",
                        "a declared hotspot variant",
                        variant,
                        remedy="Non-hotspot calls never enter the mutation feature.",
                    )
            if tuple(sorted(variants)) != variants:
                _wrong(
                    "E-SCHEMA-001",
                    f"features/hotspot_variants/{gene}",
                    "variants in ascending order",
                    variants,
                )
            if len(set(variants)) != len(variants):
                _wrong(
                    "E-MAP-001",
                    f"features/hotspot_variants/{gene}",
                    "unique variants",
                    variants,
                )
            hotspot[gene] = variants
        self._validate_zmap(self.expression_z, "expression_z")
        self._validate_zmap(self.copy_number, "copy_number")
        object.__setattr__(self, "hotspot_variants", _frozen(hotspot))
        object.__setattr__(
            self,
            "expression_z",
            _frozen({gene: self.expression_z[gene] for gene in EXPRESSION_GENES}),
        )
        object.__setattr__(
            self,
            "copy_number",
            _frozen({gene: self.copy_number[gene] for gene in COPY_NUMBER_GENES}),
        )

    def _validate_zmap(self, values: Any, path: str) -> None:
        if not isinstance(values, Mapping):
            _wrong(
                "E-SCHEMA-001",
                f"features/{path}",
                "a mapping gene -> value or None",
                type(values).__name__,
            )
        expected = set(EXPRESSION_GENES)
        if set(values) != expected:
            _wrong("E-MAP-001", f"features/{path}", sorted(expected), sorted(values))
        for gene in EXPRESSION_GENES:
            _number_or_none(values[gene], f"features/{path}/{gene}")

    @property
    def hotspot_genes(self) -> frozenset[str]:
        return frozenset(self.hotspot_variants)

    @property
    def missing_expression(self) -> tuple[str, ...]:
        return tuple(gene for gene in EXPRESSION_GENES if self.expression_z[gene] is None)

    @property
    def missing_copy_number(self) -> tuple[str, ...]:
        return tuple(gene for gene in COPY_NUMBER_GENES if self.copy_number[gene] is None)

    def hotspot_call(self, gene: str) -> bool:
        return gene in self.hotspot_variants

    def to_dict(self) -> dict[str, Any]:
        return {
            "depmap_id": self.depmap_id,
            "hotspot_variants": {
                gene: list(variants) for gene, variants in self.hotspot_variants.items()
            },
            "expression_z": dict(self.expression_z),
            "copy_number": dict(self.copy_number),
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


@dataclass(frozen=True)
class CellLineFeatureDataset:
    """Frozen feature table built from declared mutation/expression/CN records."""

    schema: str
    cell_lines: tuple[CellLineProfile, ...]
    features: tuple[CellLineFeatures, ...]
    expression_genes: tuple[str, ...]
    copy_number_genes: tuple[str, ...]
    zscore_rule: str
    mutation_absence_semantics: str
    mutation_count: int
    hotspot_mutation_count: int
    fixture_manifest_digest: str = ""
    content_digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != FEATURE_DATASET_SCHEMA:
            _wrong("E-SCHEMA-001", "dataset/schema", FEATURE_DATASET_SCHEMA, self.schema)
        if not isinstance(self.cell_lines, tuple) or not self.cell_lines:
            _wrong("E-SCHEMA-001", "dataset/cell_lines", "a non-empty tuple", self.cell_lines)
        if not isinstance(self.features, tuple) or not self.features:
            _wrong("E-SCHEMA-001", "dataset/features", "a non-empty tuple", self.features)
        ids = tuple(profile.depmap_id for profile in self.cell_lines)
        if len(set(ids)) != len(ids):
            _wrong("E-MAP-001", "dataset/cell_lines", "unique depmap_id values", ids)
        if tuple(sorted(ids)) != ids:
            _wrong(
                "E-SCHEMA-001",
                "dataset/cell_lines",
                "cell lines in ascending depmap_id order",
                ids,
            )
        feature_ids = tuple(feature.depmap_id for feature in self.features)
        if feature_ids != ids:
            _wrong(
                "E-MAP-001",
                "dataset/features",
                ids,
                feature_ids,
                remedy="Features must align one-to-one with the declared cell lines.",
            )
        if tuple(self.expression_genes) != EXPRESSION_GENES:
            _wrong("E-MAP-001", "dataset/expression_genes", list(EXPRESSION_GENES), list(self.expression_genes))
        if tuple(self.copy_number_genes) not in {(), COPY_NUMBER_GENES}:
            _wrong(
                "E-MAP-001",
                "dataset/copy_number_genes",
                [list(COPY_NUMBER_GENES), []],
                list(self.copy_number_genes),
            )
        if self.zscore_rule != ZSCORE_RULE:
            _wrong("E-SCHEMA-001", "dataset/zscore_rule", ZSCORE_RULE, self.zscore_rule)
        if self.mutation_absence_semantics != MUTATION_ABSENCE_SEMANTICS:
            _wrong(
                "E-SCHEMA-001",
                "dataset/mutation_absence_semantics",
                MUTATION_ABSENCE_SEMANTICS,
                self.mutation_absence_semantics,
            )
        _integer(self.mutation_count, "dataset/mutation_count")
        _integer(self.hotspot_mutation_count, "dataset/hotspot_mutation_count")
        if self.hotspot_mutation_count > self.mutation_count:
            _wrong(
                "E-NUM-001",
                "dataset/hotspot_mutation_count",
                "<= mutation_count",
                self.hotspot_mutation_count,
            )
        if self.fixture_manifest_digest:
            _sha256(self.fixture_manifest_digest, "dataset/fixture_manifest_digest")
        computed = stable_digest(self._content_payload())
        if self.content_digest and self.content_digest != computed:
            _wrong(
                "E-REF-001",
                "dataset/content_digest",
                computed,
                self.content_digest,
                remedy="The content digest binds the parsed feature semantics.",
            )
        object.__setattr__(self, "content_digest", computed)

    def _content_payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "cell_lines": [profile.to_dict() for profile in self.cell_lines],
            "features": [feature.to_dict() for feature in self.features],
            "expression_genes": list(self.expression_genes),
            "copy_number_genes": list(self.copy_number_genes),
            "zscore_rule": self.zscore_rule,
            "mutation_absence_semantics": self.mutation_absence_semantics,
            "mutation_count": self.mutation_count,
            "hotspot_mutation_count": self.hotspot_mutation_count,
        }

    @property
    def digest(self) -> str:
        return self.content_digest

    @property
    def cell_line_ids(self) -> tuple[str, ...]:
        return tuple(profile.depmap_id for profile in self.cell_lines)

    @property
    def feature_map(self) -> Mapping[str, CellLineFeatures]:
        return MappingProxyType({feature.depmap_id: feature for feature in self.features})

    @property
    def copy_number_available(self) -> bool:
        return bool(self.copy_number_genes)

    def to_dict(self) -> dict[str, Any]:
        return self._content_payload()

    def requirement(self, depmap_id: str) -> CellLineFeatures:
        for feature in self.features:
            if feature.depmap_id == depmap_id:
                return feature
        _wrong(
            "E-MAP-001",
            "dataset/features",
            "a declared cell-line depmap_id",
            depmap_id,
        )
        raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# Feature construction and the declared activity link


def compute_expression_zscores(
    cell_lines: Sequence[CellLineProfile],
    expression: Sequence[ExpressionRecord],
) -> Mapping[str, Mapping[str, float | None]]:
    """Return ``depmap_id -> gene -> z`` using the declared cohort rule.

    Population standard deviation (``ddof=0``) is computed per gene over the
    non-missing observations of the provided cohort.  Missing values stay
    missing; a gene with fewer than two observations or zero variance reports a
    missing z for every cell line rather than a fabricated zero.
    """

    if not cell_lines:
        _wrong("E-SCHEMA-001", "expression/cell_lines", "at least one cell line", 0)
    ids = tuple(profile.depmap_id for profile in cell_lines)
    if len(set(ids)) != len(ids):
        _wrong("E-MAP-001", "expression/cell_lines", "unique depmap_id values", ids)
    grid: dict[tuple[str, str], float | None] = {}
    for record in expression:
        if record.cell_line not in set(ids):
            _wrong(
                "E-MAP-001",
                "expression/cell_line",
                "a declared cell line",
                record.cell_line,
            )
        key = (record.cell_line, record.gene)
        if key in grid:
            _wrong(
                "E-SCHEMA-001",
                "expression/rows",
                f"exactly one row per (cell_line, gene); duplicate {key}",
                record.to_dict(),
            )
        grid[key] = record.log2_expression
    missing_pairs = [
        (cell_line, gene)
        for cell_line in ids
        for gene in EXPRESSION_GENES
        if (cell_line, gene) not in grid
    ]
    if missing_pairs:
        _wrong(
            "E-MAP-001",
            "expression/rows",
            "a complete cell-line x gene grid",
            missing_pairs,
            remedy="A missing observation is encoded as NA; an absent row is a schema error.",
        )
    scores: dict[str, dict[str, float | None]] = {cell_line: {} for cell_line in ids}
    for gene in EXPRESSION_GENES:
        observed = [grid[(cell_line, gene)] for cell_line in ids]
        values = [value for value in observed if value is not None]
        if len(values) < 2:
            for cell_line in ids:
                scores[cell_line][gene] = None
            continue
        mean = math.fsum(values) / len(values)
        variance = math.fsum((value - mean) ** 2 for value in values) / len(values)
        std = math.sqrt(max(variance, 0.0))
        if std == 0.0:
            for cell_line in ids:
                scores[cell_line][gene] = None
            continue
        for cell_line, value in zip(ids, observed):
            scores[cell_line][gene] = None if value is None else (value - mean) / std
    return MappingProxyType(
        {
            cell_line: MappingProxyType(dict(scores[cell_line]))
            for cell_line in ids
        }
    )


def build_cell_line_features(
    cell_lines: Sequence[CellLineProfile],
    mutations: Sequence[MutationRecord],
    expression: Sequence[ExpressionRecord],
    copy_number: Sequence[CopyNumberRecord] | None = None,
) -> CellLineFeatureDataset:
    """Build the frozen feature table from declared molecular records.

    Mutation absence is the declared ``not_called_mutated`` semantics, never a
    missing-value fill.  Expression z-scores are computed with
    :func:`compute_expression_zscores`; copy number is optional and, when
    supplied, must be a complete grid with ``NA`` for missing observations.
    """

    profiles = tuple(cell_lines)
    if not profiles:
        _wrong("E-SCHEMA-001", "features/cell_lines", "at least one cell line", 0)
    for profile in profiles:
        if not isinstance(profile, CellLineProfile):
            _wrong(
                "E-SCHEMA-001",
                "features/cell_lines",
                "CellLineProfile instances",
                type(profile).__name__,
            )
    ids = tuple(profile.depmap_id for profile in profiles)
    if len(set(ids)) != len(ids):
        _wrong("E-MAP-001", "features/cell_lines", "unique depmap_id values", ids)
    known = set(ids)
    mutation_rows = tuple(mutations)
    for record in mutation_rows:
        if not isinstance(record, MutationRecord):
            _wrong(
                "E-SCHEMA-001",
                "features/mutations",
                "MutationRecord instances",
                type(record).__name__,
            )
        if record.cell_line not in known:
            _wrong(
                "E-MAP-001",
                "features/mutations/cell_line",
                "a declared cell line",
                record.cell_line,
            )
    mutation_keys = [
        (record.cell_line, record.gene, record.protein_change) for record in mutation_rows
    ]
    if len(set(mutation_keys)) != len(mutation_keys):
        _wrong("E-MAP-001", "features/mutations", "unique (cell_line, gene, protein_change) rows", mutation_keys)
    hotspot_by_cell: dict[str, dict[str, list[str]]] = {cell_line: {} for cell_line in ids}
    hotspot_mutation_count = 0
    for record in mutation_rows:
        if record.is_hotspot:
            hotspot_mutation_count += 1
            hotspot_by_cell[record.cell_line].setdefault(record.gene, []).append(
                record.protein_change
            )
    expression_rows = tuple(expression)
    for record in expression_rows:
        if not isinstance(record, ExpressionRecord):
            _wrong(
                "E-SCHEMA-001",
                "features/expression",
                "ExpressionRecord instances",
                type(record).__name__,
            )
    scores = compute_expression_zscores(profiles, expression_rows)
    cn_genes: tuple[str, ...] = ()
    cn_values: dict[tuple[str, str], float | None] = {}
    if copy_number is not None:
        cn_genes = COPY_NUMBER_GENES
        cn_rows = tuple(copy_number)
        for record in cn_rows:
            if not isinstance(record, CopyNumberRecord):
                _wrong(
                    "E-SCHEMA-001",
                    "features/copy_number",
                    "CopyNumberRecord instances",
                    type(record).__name__,
                )
            if record.cell_line not in known:
                _wrong(
                    "E-MAP-001",
                    "features/copy_number/cell_line",
                    "a declared cell line",
                    record.cell_line,
                )
            key = (record.cell_line, record.gene)
            if key in cn_values:
                _wrong(
                    "E-SCHEMA-001",
                    "features/copy_number/rows",
                    f"exactly one row per (cell_line, gene); duplicate {key}",
                    record.copy_number,
                )
            cn_values[key] = record.copy_number
        missing = [
            (cell_line, gene)
            for cell_line in ids
            for gene in COPY_NUMBER_GENES
            if (cell_line, gene) not in cn_values
        ]
        if missing:
            _wrong(
                "E-MAP-001",
                "features/copy_number/rows",
                "a complete cell-line x gene grid",
                missing,
                remedy="A missing observation is encoded as NA; an absent row is a schema error.",
            )
    features: list[CellLineFeatures] = []
    for cell_line in sorted(ids):
        variants = hotspot_by_cell[cell_line]
        features.append(
            CellLineFeatures(
                depmap_id=cell_line,
                hotspot_variants={
                    gene: tuple(sorted(variants[gene])) for gene in HOTSPOT_GENES if gene in variants
                },
                expression_z={
                    gene: scores[cell_line][gene] for gene in EXPRESSION_GENES
                },
                copy_number={
                    gene: cn_values.get((cell_line, gene)) for gene in COPY_NUMBER_GENES
                },
            )
        )
    ordered_profiles = tuple(sorted(profiles, key=lambda profile: profile.depmap_id))
    return CellLineFeatureDataset(
        schema=FEATURE_DATASET_SCHEMA,
        cell_lines=ordered_profiles,
        features=tuple(features),
        expression_genes=EXPRESSION_GENES,
        copy_number_genes=cn_genes,
        zscore_rule=ZSCORE_RULE,
        mutation_absence_semantics=MUTATION_ABSENCE_SEMANTICS,
        mutation_count=len(mutation_rows),
        hotspot_mutation_count=hotspot_mutation_count,
    )


def pathway_activity(
    features: CellLineFeatures,
    coefficients: ActivityCoefficients,
) -> PathwayActivity:
    """Evaluate the design §3 declared steady-state activity link.

    ``log(u_c) = b0 + sum_g b_g^mut * hotspot_g + sum_g b_g^z * z_g`` and
    ``u_c = exp(log(u_c))``.  Coefficients are global; the function accepts no
    per-cell parameter.  A missing expression z enters the link as a declared
    zero contribution and is reported in ``imputed_expression``.
    """

    if not isinstance(features, CellLineFeatures):
        _wrong(
            "E-SCHEMA-001",
            "activity/features",
            "a CellLineFeatures",
            type(features).__name__,
        )
    if not isinstance(coefficients, ActivityCoefficients):
        _wrong(
            "E-SCHEMA-001",
            "activity/coefficients",
            "an ActivityCoefficients",
            type(coefficients).__name__,
        )
    contributions: list[ActivityContribution] = [
        ActivityContribution(
            parameter=INTERCEPT_PARAMETER,
            feature_kind="intercept",
            feature="intercept",
            feature_value=1.0,
            contribution=coefficients.intercept,
        )
    ]
    log_activity = coefficients.intercept
    for gene in HOTSPOT_GENES:
        flag = 1.0 if features.hotspot_call(gene) else 0.0
        term = coefficients.mutation_effects[gene] * flag
        log_activity += term
        contributions.append(
            ActivityContribution(
                parameter=MUTATION_COEFFICIENT_PARAMETERS[gene],
                feature_kind="hotspot_mutation",
                feature=gene,
                feature_value=flag,
                contribution=term,
            )
        )
    imputed: list[str] = []
    for gene in EXPRESSION_GENES:
        value = features.expression_z[gene]
        if value is None:
            imputed.append(gene)
            feature_value = 0.0
        else:
            feature_value = value
        term = coefficients.expression_effects[gene] * feature_value
        log_activity += term
        contributions.append(
            ActivityContribution(
                parameter=EXPRESSION_COEFFICIENT_PARAMETERS[gene],
                feature_kind="expression_zscore",
                feature=gene,
                feature_value=feature_value,
                contribution=term,
            )
        )
    log_activity = _number(log_activity, "activity/log_activity")
    try:
        activity = math.exp(log_activity)
    except OverflowError:
        _wrong(
            "E-NUM-001",
            "activity/log_activity",
            "a log-activity whose exponential is finite",
            log_activity,
            remedy="Overflow is rejected instead of emitting a non-finite activity.",
        )
    if not math.isfinite(activity) or activity <= 0.0:
        _wrong("E-NUM-001", "activity/activity", "a finite positive activity", activity)
    return PathwayActivity(
        depmap_id=features.depmap_id,
        log_activity=log_activity,
        activity=activity,
        contributions=tuple(contributions),
        imputed_expression=tuple(imputed),
    )


def auc_link(
    log_activity: float,
    *,
    drug_offset: float,
    log_potency: float,
) -> float:
    """Declared downstream AUC link: ``sigmoid(a_d + log(u_c) - logK_d)``.

    This is a declared steady-state link, not a time-resolved kinetic model and
    not an absolute concentration claim.  Stage N-2 owns fitting ``a_d`` and
    ``logK_d``; N-1 only freezes the formula.
    """

    _number(log_activity, "auc_link/log_activity")
    _number(drug_offset, "auc_link/drug_offset")
    _number(log_potency, "auc_link/log_potency")
    argument = drug_offset + log_activity - log_potency
    if argument >= 0.0:
        return 1.0 / (1.0 + math.exp(-argument))
    exponential = math.exp(argument)
    return exponential / (1.0 + exponential)


# ---------------------------------------------------------------------------
# Synthetic fixture: committed bytes, deterministic SHA, no real data


FIXTURE_ID = "stage_n_pathways_synthetic"
FIXTURE_VERSION = "1.0.0"
CREATED_AT = "2026-12-12"
FIXTURE_LICENSE_ID = "CC0-1.0"
FIXTURE_LICENSE_URI = "https://creativecommons.org/publicdomain/zero/1.0/"
FIXTURE_ATTRIBUTION = (
    "Self-authored deterministic synthetic Stage N-1 pathway/feature fixture. "
    "No DepMap, CCLE or PRISM data bytes are included or redistributed; gene "
    "symbols and pathway nomenclature are public identifiers only."
)
FIXTURE_MANIFEST_NAME = "manifest.json"

NODE_COLUMNS: tuple[str, ...] = (
    "node_id",
    "label",
    "entity_kind",
    "role",
    "member_genes",
    "description",
)
EDGE_COLUMNS: tuple[str, ...] = (
    "edge_id",
    "source",
    "target",
    "sign",
    "effect",
    "is_feedback",
    "mechanism",
    "evidence",
)
PARAMETER_COLUMNS: tuple[str, ...] = (
    "name",
    "unit",
    "role",
    "fixed",
    "default_value",
    "bounds_lower",
    "bounds_upper",
    "provenance_kind",
    "provenance_reference",
    "provenance_verified",
    "citation",
)
COEFFICIENT_COLUMNS: tuple[str, ...] = ("parameter", "value")
CELL_LINE_COLUMNS: tuple[str, ...] = ("depmap_id", "ccle_name", "tissue", "lineage")
MUTATION_COLUMNS: tuple[str, ...] = (
    "cell_line",
    "gene",
    "protein_change",
    "variant_classification",
    "hotspot",
)
EXPRESSION_COLUMNS: tuple[str, ...] = ("cell_line", "gene", "log2_expression")
COPY_NUMBER_COLUMNS: tuple[str, ...] = ("cell_line", "gene", "copy_number")

_TABLE_SCHEMAS: Mapping[str, str] = MappingProxyType(
    {
        "pathway_nodes.tsv": "cytoweave.stage_n.pathway_nodes/v1",
        "pathway_edges.tsv": "cytoweave.stage_n.pathway_edges/v1",
        "pathway_parameters.tsv": "cytoweave.stage_n.pathway_parameters/v1",
        "activity_coefficients.tsv": "cytoweave.stage_n.activity_coefficients/v1",
        "cell_lines.tsv": "cytoweave.stage_n.cell_lines/v1",
        "mutations.tsv": "cytoweave.stage_n.mutations/v1",
        "expression.tsv": "cytoweave.stage_n.expression/v1",
        "copy_number.tsv": "cytoweave.stage_n.copy_number/v1",
    }
)
_FIXTURE_MEMBERS: tuple[tuple[str, str], ...] = (
    ("pathway_nodes.tsv", "pathway_node_table"),
    ("pathway_edges.tsv", "pathway_edge_table"),
    ("pathway_parameters.tsv", "parameter_registry_table"),
    ("activity_coefficients.tsv", "example_activity_coefficients"),
    ("cell_lines.tsv", "cell_line_manifest"),
    ("mutations.tsv", "mutation_table"),
    ("expression.tsv", "expression_table"),
    ("copy_number.tsv", "copy_number_table"),
    ("README.md", "documentation"),
)

# Committed synthetic cell lines (self-authored; identifiers are synthetic).
_FIXTURE_CELL_LINES: tuple[tuple[str, str, str, str], ...] = (
    ("ACH-000001", "SYN_LUNG_A", "lung", "lung adenocarcinoma"),
    ("ACH-000002", "SYN_COLON_A", "colon", "colorectal adenocarcinoma"),
    ("ACH-000003", "SYN_MELANOMA_A", "skin", "melanoma"),
    ("ACH-000004", "SYN_THYROID_A", "thyroid", "thyroid carcinoma"),
    ("ACH-000005", "SYN_LUNG_B", "lung", "non-small cell lung carcinoma"),
    ("ACH-000006", "SYN_PANCREAS_A", "pancreas", "pancreatic adenocarcinoma"),
    ("ACH-000007", "SYN_MELANOMA_B", "skin", "melanoma"),
    ("ACH-000008", "SYN_BREAST_A", "breast", "breast carcinoma"),
    ("ACH-000009", "SYN_OVARY_A", "ovary", "ovarian carcinoma"),
    ("ACH-000010", "SYN_COLON_B", "colon", "colorectal adenocarcinoma"),
)

_FIXTURE_MUTATIONS: tuple[tuple[str, str, str, str, bool], ...] = (
    ("ACH-000001", "BRAF", "p.V600E", "Missense_Mutation", True),
    ("ACH-000002", "KRAS", "p.G12D", "Missense_Mutation", True),
    ("ACH-000003", "NRAS", "p.Q61R", "Missense_Mutation", True),
    ("ACH-000004", "BRAF", "p.K601E", "Missense_Mutation", True),
    ("ACH-000005", "KRAS", "p.G12C", "Missense_Mutation", True),
    ("ACH-000005", "NRAS", "p.G13D", "Missense_Mutation", True),
    ("ACH-000006", "KRAS", "p.A59T", "Missense_Mutation", False),
    ("ACH-000007", "BRAF", "p.V600K", "Missense_Mutation", True),
    ("ACH-000009", "TP53", "p.R175H", "Missense_Mutation", False),
    ("ACH-000010", "KRAS", "p.Q61H", "Missense_Mutation", True),
)

# log2(TPM + 1) values in EXPRESSION_GENES order; None is an explicit NA.
_FIXTURE_EXPRESSION: tuple[tuple[str, tuple[float | None, ...]], ...] = (
    ("ACH-000001", (7.5, 8.2, 6.8, 6.1, 9.2, 8.8, 7.1)),
    ("ACH-000002", (6.9, 5.4, 7.2, 6.8, 9.5, 9.0, 6.4)),
    ("ACH-000003", (7.8, 6.1, 6.5, 5.9, 8.9, 8.4, 7.9)),
    ("ACH-000004", (5.6, 7.9, 7.0, 6.5, 9.1, 8.7, None)),
    ("ACH-000005", (8.1, 5.8, 6.9, 7.1, 9.8, 9.3, 8.2)),
    ("ACH-000006", (6.2, 5.2, 7.5, 6.6, 9.0, 8.5, 7.4)),
    ("ACH-000007", (7.1, 7.6, 6.3, 6.0, 9.3, 8.9, 6.9)),
    ("ACH-000008", (6.7, 5.0, 6.6, 5.7, 8.7, 8.3, 6.1)),
    ("ACH-000009", (7.4, 5.6, 7.1, 6.3, 9.4, 9.1, 7.6)),
    ("ACH-000010", (6.5, 6.3, 6.8, 6.9, 9.6, 9.2, 7.8)),
)

# Gene-level copy number in COPY_NUMBER_GENES order (relative scale; optional).
_FIXTURE_COPY_NUMBER: tuple[tuple[str, tuple[float | None, ...]], ...] = (
    ("ACH-000001", (1.2, 0.4, 0.1, -0.2, 0.3, 0.0, -0.5)),
    ("ACH-000002", (0.6, -0.3, 0.2, 0.4, -0.1, 0.1, 0.2)),
    ("ACH-000003", (0.9, 0.1, -0.2, 0.0, 0.4, -0.1, -0.3)),
    ("ACH-000004", (0.2, 1.1, 0.3, 0.1, -0.2, 0.2, 0.1)),
    ("ACH-000005", (1.5, -0.4, 0.0, 0.2, 0.5, 0.3, 0.4)),
    ("ACH-000006", (0.3, -0.1, 0.4, -0.3, 0.1, None, 0.0)),
    ("ACH-000007", (0.7, 0.6, 0.2, 0.3, -0.2, 0.1, -0.4)),
    ("ACH-000008", (-0.1, -0.2, 0.1, -0.1, 0.2, 0.0, 0.3)),
    ("ACH-000009", (0.4, 0.0, -0.3, 0.2, 0.1, 0.2, 0.0)),
    ("ACH-000010", (0.5, 0.2, 0.3, 0.0, 0.2, -0.1, 0.1)),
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
_MANIFEST_FILE_KEYS = frozenset({"path", "role", "schema", "bytes", "sha256", "rows", "columns"})


def _fixture_records() -> tuple[
    tuple[CellLineProfile, ...],
    tuple[MutationRecord, ...],
    tuple[ExpressionRecord, ...],
    tuple[CopyNumberRecord, ...],
]:
    profiles = tuple(
        CellLineProfile(
            depmap_id=row[0],
            ccle_name=row[1],
            tissue=row[2],
            lineage=row[3],
        )
        for row in _FIXTURE_CELL_LINES
    )
    mutations = tuple(
        MutationRecord(
            cell_line=row[0],
            gene=row[1],
            protein_change=row[2],
            variant_classification=row[3],
            declared_hotspot=row[4],
        )
        for row in _FIXTURE_MUTATIONS
    )
    expression = tuple(
        ExpressionRecord(cell_line=cell_line, gene=gene, log2_expression=value)
        for cell_line, values in _FIXTURE_EXPRESSION
        for gene, value in zip(EXPRESSION_GENES, values)
    )
    copy_number = tuple(
        CopyNumberRecord(cell_line=cell_line, gene=gene, copy_number=value)
        for cell_line, values in _FIXTURE_COPY_NUMBER
        for gene, value in zip(COPY_NUMBER_GENES, values)
    )
    return profiles, mutations, expression, copy_number


def _fixture_dataset() -> CellLineFeatureDataset:
    profiles, mutations, expression, copy_number = _fixture_records()
    return build_cell_line_features(profiles, mutations, expression, copy_number)


def _fixture_counts(dataset: CellLineFeatureDataset) -> dict[str, int]:
    return {
        "cell_lines": len(dataset.cell_lines),
        "mutations": dataset.mutation_count,
        "hotspot_mutations": dataset.hotspot_mutation_count,
        "non_hotspot_mutations": dataset.mutation_count - dataset.hotspot_mutation_count,
        "expression_rows": len(dataset.cell_lines) * len(EXPRESSION_GENES),
        "expression_missing": sum(len(feature.missing_expression) for feature in dataset.features),
        "copy_number_rows": len(dataset.cell_lines) * len(COPY_NUMBER_GENES),
        "copy_number_missing": sum(
            len(feature.missing_copy_number) for feature in dataset.features
        ),
        "pathway_nodes": len(PATHWAY_MODULE.nodes),
        "pathway_edges": len(PATHWAY_MODULE.edges),
        "parameters": len(PARAMETER_REGISTRY.parameters),
        "activity_coefficients": len(ACTIVITY_COEFFICIENT_PARAMETERS),
    }


def _tsv_bytes(columns: Sequence[str], rows: Iterable[Sequence[str]]) -> bytes:
    lines = ["\t".join(columns)]
    lines.extend("\t".join(row) for row in rows)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _fixture_member_bytes(dataset: CellLineFeatureDataset) -> dict[str, bytes]:
    members: dict[str, bytes] = {}
    members["pathway_nodes.tsv"] = _tsv_bytes(
        NODE_COLUMNS,
        (
            (
                node.node_id,
                node.label,
                node.entity_kind,
                node.role,
                ",".join(node.member_genes),
                node.description,
            )
            for node in PATHWAY_MODULE.nodes
        ),
    )
    members["pathway_edges.tsv"] = _tsv_bytes(
        EDGE_COLUMNS,
        (
            (
                edge.edge_id,
                edge.source,
                edge.target,
                str(edge.sign),
                edge.effect,
                "true" if edge.is_feedback else "false",
                edge.mechanism,
                edge.evidence,
            )
            for edge in PATHWAY_MODULE.edges
        ),
    )

    def parameter_rows() -> Iterable[Sequence[str]]:
        for spec in PARAMETER_REGISTRY.parameters:
            bounds_lower = "NA" if spec.bounds is None else _format_float(spec.bounds[0])
            bounds_upper = "NA" if spec.bounds is None else _format_float(spec.bounds[1])
            default = (
                "NA" if spec.default_value is None else _format_float(spec.default_value)
            )
            citation = "NA" if spec.provenance.citation is None else spec.provenance.citation
            yield (
                spec.name,
                spec.unit,
                spec.role,
                "true" if spec.fixed else "false",
                default,
                bounds_lower,
                bounds_upper,
                spec.provenance.kind,
                spec.provenance.reference,
                "true" if spec.provenance.verified else "false",
                citation,
            )

    members["pathway_parameters.tsv"] = _tsv_bytes(PARAMETER_COLUMNS, parameter_rows())
    members["activity_coefficients.tsv"] = _tsv_bytes(
        COEFFICIENT_COLUMNS,
        (
            (name, _format_float(value))
            for name, value in EXAMPLE_ACTIVITY_COEFFICIENTS.flat().items()
        ),
    )
    members["cell_lines.tsv"] = _tsv_bytes(
        CELL_LINE_COLUMNS,
        (
            (profile.depmap_id, profile.ccle_name, profile.tissue, profile.lineage)
            for profile in dataset.cell_lines
        ),
    )
    members["mutations.tsv"] = _tsv_bytes(
        MUTATION_COLUMNS,
        (
            (
                record.cell_line,
                record.gene,
                record.protein_change,
                record.variant_classification,
                "true" if record.is_hotspot else "false",
            )
            for record in _fixture_records()[1]
        ),
    )
    members["expression.tsv"] = _tsv_bytes(
        EXPRESSION_COLUMNS,
        (
            (
                record.cell_line,
                record.gene,
                "NA"
                if record.log2_expression is None
                else _format_float(record.log2_expression),
            )
            for record in _fixture_records()[2]
        ),
    )
    members["copy_number.tsv"] = _tsv_bytes(
        COPY_NUMBER_COLUMNS,
        (
            (
                record.cell_line,
                record.gene,
                "NA" if record.copy_number is None else _format_float(record.copy_number),
            )
            for record in _fixture_records()[3]
        ),
    )
    counts = _fixture_counts(dataset)
    members["README.md"] = _fixture_readme(counts).encode("utf-8")
    return members


def _fixture_readme(counts: Mapping[str, int]) -> str:
    return (
        "# Stage N-1 ERK pathway/feature synthetic fixture\n"
        "\n"
        "Self-authored deterministic synthetic data, CC0 1.0.  It contains **no**\n"
        "DepMap, CCLE or PRISM bytes; cell lines, mutations, expression values and\n"
        "copy numbers are synthetic.  The module structure and parameter registry\n"
        "tables are pinned snapshots of `cytoweave.stage_n_pathways` so a silent\n"
        "structural drift fails the tests.\n"
        "\n"
        "Semantics: missing values use the token `NA` and are never zero-filled;\n"
        "mutation absence means `not_called_mutated`; hotspot calls are re-derived\n"
        "from the frozen registry and a declared `hotspot` value that disagrees is\n"
        "rejected; expression z-scores use the declared cohort population standard\n"
        "deviation (`ddof=0`).\n"
        "\n"
        f"Declared counts: {counts['cell_lines']} cell lines, "
        f"{counts['mutations']} mutation rows ({counts['hotspot_mutations']} hotspot), "
        f"{counts['expression_rows']} expression rows "
        f"({counts['expression_missing']} missing), {counts['copy_number_rows']} copy-number rows "
        f"({counts['copy_number_missing']} missing), {counts['pathway_nodes']} nodes, "
        f"{counts['pathway_edges']} edges, {counts['parameters']} parameters, "
        f"{counts['activity_coefficients']} example activity coefficients.\n"
        "\n"
        "Regenerate deterministically from the repository root:\n"
        "\n"
        "```bash\n"
        "PYTHONPATH=src python3 -c \"from cytoweave.stage_n_pathways import "
        "write_synthetic_fixture; write_synthetic_fixture(force=True)\"\n"
        "PYTHONPATH=src python3 -m pytest -q tests/test_stage_n_pathways.py\n"
        "```\n"
        "\n"
        "A deliberate regeneration must update the pinned digests in\n"
        "`tests/test_stage_n_pathways.py` in the same change; the loader rejects\n"
        "silent byte drift.\n"
    )


def _member_payload(
    members: Mapping[str, bytes], counts: Mapping[str, int]
) -> list[dict[str, Any]]:
    columns_by_name: dict[str, list[str]] = {
        "pathway_nodes.tsv": list(NODE_COLUMNS),
        "pathway_edges.tsv": list(EDGE_COLUMNS),
        "pathway_parameters.tsv": list(PARAMETER_COLUMNS),
        "activity_coefficients.tsv": list(COEFFICIENT_COLUMNS),
        "cell_lines.tsv": list(CELL_LINE_COLUMNS),
        "mutations.tsv": list(MUTATION_COLUMNS),
        "expression.tsv": list(EXPRESSION_COLUMNS),
        "copy_number.tsv": list(COPY_NUMBER_COLUMNS),
        "README.md": [],
    }
    rows_by_name: dict[str, int | None] = {
        "pathway_nodes.tsv": counts["pathway_nodes"],
        "pathway_edges.tsv": counts["pathway_edges"],
        "pathway_parameters.tsv": counts["parameters"],
        "activity_coefficients.tsv": counts["activity_coefficients"],
        "cell_lines.tsv": counts["cell_lines"],
        "mutations.tsv": counts["mutations"],
        "expression.tsv": counts["expression_rows"],
        "copy_number.tsv": counts["copy_number_rows"],
        "README.md": None,
    }
    payload: list[dict[str, Any]] = []
    for name, role in _FIXTURE_MEMBERS:
        raw = members[name]
        payload.append(
            {
                "path": name,
                "role": role,
                "schema": _TABLE_SCHEMAS.get(name),
                "bytes": len(raw),
                "sha256": _sha256_bytes(raw),
                "rows": rows_by_name[name],
                "columns": columns_by_name[name],
            }
        )
    return payload


def write_synthetic_fixture(
    destination: str | Path = FIXTURE_DIR, *, force: bool = False
) -> Path:
    """Write the deterministic self-authored CC0 pathway/feature fixture.

    Returns the manifest path.  A non-empty destination requires ``force=True``;
    a deliberate regeneration must update the pinned digests in
    ``tests/test_stage_n_pathways.py`` in the same change.
    """

    target = Path(destination)
    if target.exists():
        if not target.is_dir():
            _wrong("E-SCHEMA-001", "fixture/destination", "a directory", str(target))
        if any(target.iterdir()) and not force:
            _wrong(
                "E-SCHEMA-001",
                "fixture/destination",
                "an empty directory or force=True",
                "existing members",
                remedy="Regenerating overwrites pinned fixture bytes; opt in explicitly.",
            )
    target.mkdir(parents=True, exist_ok=True)
    dataset = _fixture_dataset()
    members = _fixture_member_bytes(dataset)
    counts = _fixture_counts(dataset)
    manifest = {
        "schema": FIXTURE_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "created_at": CREATED_AT,
        "license": FIXTURE_LICENSE_ID,
        "license_uri": FIXTURE_LICENSE_URI,
        "attribution": FIXTURE_ATTRIBUTION,
        "data_provenance": "self_authored_deterministic_synthetic",
        "network_used": False,
        "real_data": False,
        "semantics": {
            "missing_token": "NA",
            "zero_fill": False,
            "mutation_absence": MUTATION_ABSENCE_SEMANTICS,
            "zscore_rule": ZSCORE_RULE,
            "zscore_zero_variance_policy": ZSCORE_ZERO_VARIANCE_POLICY,
        },
        "counts": dict(counts),
        "files": _member_payload(members, counts),
        "content_digest": dataset.content_digest,
    }
    for name, _role in _FIXTURE_MEMBERS:
        (target / name).write_bytes(members[name])
    (target / FIXTURE_MANIFEST_NAME).write_bytes(_json_bytes(manifest))
    return target / FIXTURE_MANIFEST_NAME


def _safe_member_name(path: Any, path_ref: str) -> str:
    if not isinstance(path, str) or not path:
        _wrong("E-SCHEMA-001", path_ref, "a non-empty member path", path)
    if path in {".", ".."} or "/" in path or "\\" in path or path.startswith("."):
        _wrong(
            "E-SCHEMA-001",
            path_ref,
            "a flat relative member name",
            path,
            remedy="Fixture members are flat files; traversal is rejected.",
        )
    return path


def _read_json_bytes(raw: bytes, name: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        _wrong("E-SCHEMA-001", name, "valid UTF-8 JSON", "invalid JSON")
        raise AssertionError("unreachable")


def _read_tsv_bytes(raw: bytes, name: str) -> tuple[list[str], list[tuple[int, list[str]]]]:
    if raw.startswith(b"\xef\xbb\xbf"):
        _wrong("E-SCHEMA-001", name, "no UTF-8 byte-order mark", "BOM")
    if b"\r" in raw:
        _wrong("E-SCHEMA-001", name, "LF line endings", "CR")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _wrong("E-SCHEMA-001", name, "valid UTF-8 text", "invalid UTF-8")
        raise AssertionError("unreachable")
    if not text.endswith("\n"):
        _wrong("E-SCHEMA-001", name, "a trailing LF newline", "no trailing newline")
    lines = text[:-1].split("\n")
    if not lines or not lines[0]:
        _wrong("E-SCHEMA-001", name, "a non-empty header row", lines[:1])
    header = lines[0].split("\t")
    rows: list[tuple[int, list[str]]] = []
    for offset, line in enumerate(lines[1:], start=2):
        rows.append((offset, line.split("\t")))
    return header, rows


def _verify_member_shape(member: Mapping[str, Any], raw: bytes) -> None:
    name = member["path"]
    if name == "README.md":
        if member["rows"] is not None:
            _wrong("E-SCHEMA-001", f"manifest/files/{name}/rows", None, member["rows"])
        return
    header, rows = _read_tsv_bytes(raw, name)
    if member["rows"] != len(rows):
        _wrong("E-REF-001", f"manifest/files/{name}/rows", len(rows), member["rows"])
    if list(member["columns"]) != header:
        _wrong("E-REF-001", f"manifest/files/{name}/columns", header, list(member["columns"]))


def _load_verified_members(
    directory: str | Path,
) -> tuple[dict[str, bytes], Mapping[str, Any]]:
    root = Path(directory)
    if not root.is_dir():
        _wrong("E-REF-001", "fixture/directory", "an existing fixture directory", str(root))
    manifest_path = root / FIXTURE_MANIFEST_NAME
    if not manifest_path.is_file():
        _wrong("E-REF-001", "fixture/manifest", "the fixture manifest", FIXTURE_MANIFEST_NAME)
    manifest_raw = manifest_path.read_bytes()
    manifest = _read_json_bytes(manifest_raw, FIXTURE_MANIFEST_NAME)
    if not isinstance(manifest, Mapping):
        _wrong("E-SCHEMA-001", FIXTURE_MANIFEST_NAME, "a JSON object", type(manifest).__name__)
    extra = sorted(set(manifest) - _FIXTURE_MANIFEST_KEYS)
    missing = sorted(_FIXTURE_MANIFEST_KEYS - set(manifest))
    if extra or missing:
        _wrong(
            "E-SCHEMA-001",
            FIXTURE_MANIFEST_NAME,
            f"exactly the declared keys {sorted(_FIXTURE_MANIFEST_KEYS)}",
            {"extra": extra, "missing": missing},
        )
    if manifest["schema"] != FIXTURE_SCHEMA:
        _wrong("E-SCHEMA-001", "manifest/schema", FIXTURE_SCHEMA, manifest["schema"])
    if manifest["fixture_id"] != FIXTURE_ID:
        _wrong("E-SCHEMA-001", "manifest/fixture_id", FIXTURE_ID, manifest["fixture_id"])
    if manifest["fixture_version"] != FIXTURE_VERSION:
        _wrong("E-SCHEMA-001", "manifest/fixture_version", FIXTURE_VERSION, manifest["fixture_version"])
    if not isinstance(manifest["created_at"], str) or not _DATE.fullmatch(manifest["created_at"]):
        _wrong("E-SCHEMA-001", "manifest/created_at", "an ISO-8601 date", manifest["created_at"])
    if manifest["license"] != FIXTURE_LICENSE_ID:
        _wrong("E-SCHEMA-001", "manifest/license", FIXTURE_LICENSE_ID, manifest["license"])
    if manifest["license_uri"] != FIXTURE_LICENSE_URI:
        _wrong("E-SCHEMA-001", "manifest/license_uri", FIXTURE_LICENSE_URI, manifest["license_uri"])
    if manifest["data_provenance"] != "self_authored_deterministic_synthetic":
        _wrong(
            "E-SCHEMA-001",
            "manifest/data_provenance",
            "self_authored_deterministic_synthetic",
            manifest["data_provenance"],
        )
    if manifest["network_used"] is not False:
        _wrong("E-SCHEMA-001", "manifest/network_used", False, manifest["network_used"])
    if manifest["real_data"] is not False:
        _wrong(
            "E-SCHEMA-001",
            "manifest/real_data",
            False,
            manifest["real_data"],
            remedy="The committed N-1 fixture is synthetic; real data stays local-only.",
        )
    semantics = manifest["semantics"]
    if not isinstance(semantics, Mapping):
        _wrong("E-SCHEMA-001", "manifest/semantics", "a JSON object", type(semantics).__name__)
    expected_semantics = {
        "missing_token": "NA",
        "zero_fill": False,
        "mutation_absence": MUTATION_ABSENCE_SEMANTICS,
        "zscore_rule": ZSCORE_RULE,
        "zscore_zero_variance_policy": ZSCORE_ZERO_VARIANCE_POLICY,
    }
    if dict(semantics) != expected_semantics:
        _wrong("E-SCHEMA-001", "manifest/semantics", expected_semantics, dict(semantics))
    files = manifest["files"]
    if not isinstance(files, list) or not files:
        _wrong("E-SCHEMA-001", "manifest/files", "a non-empty array", files)
    declared: list[str] = []
    for index, entry in enumerate(files):
        if not isinstance(entry, Mapping):
            _wrong("E-SCHEMA-001", f"manifest/files[{index}]", "a JSON object", type(entry).__name__)
        entry_extra = sorted(set(entry) - _MANIFEST_FILE_KEYS)
        entry_missing = sorted(_MANIFEST_FILE_KEYS - set(entry))
        if entry_extra or entry_missing:
            _wrong(
                "E-SCHEMA-001",
                f"manifest/files[{index}]",
                f"exactly the declared keys {sorted(_MANIFEST_FILE_KEYS)}",
                {"extra": entry_extra, "missing": entry_missing},
            )
        name = _safe_member_name(entry["path"], f"manifest/files[{index}]/path")
        if name in declared:
            _wrong("E-SCHEMA-001", f"manifest/files[{index}]/path", "a unique member path", name)
        declared.append(name)
        expected_role = dict(_FIXTURE_MEMBERS)[name]
        if entry["role"] != expected_role:
            _wrong("E-SCHEMA-001", f"manifest/files[{index}]/role", expected_role, entry["role"])
        expected_schema = _TABLE_SCHEMAS.get(name)
        if entry["schema"] != expected_schema:
            _wrong(
                "E-SCHEMA-001",
                f"manifest/files[{index}]/schema",
                expected_schema,
                entry["schema"],
            )
        _integer(entry["bytes"], f"manifest/files[{index}]/bytes")
        _sha256(entry["sha256"], f"manifest/files[{index}]/sha256")
    if tuple(declared) != tuple(name for name, _role in _FIXTURE_MEMBERS):
        _wrong(
            "E-SCHEMA-001",
            "manifest/files",
            [name for name, _role in _FIXTURE_MEMBERS],
            declared,
        )
    members: dict[str, bytes] = {}
    for entry in files:
        name = entry["path"]
        path = root / name
        if not path.is_file():
            _wrong("E-REF-001", f"fixture/{name}", "an existing member file", name)
        raw = path.read_bytes()
        if len(raw) != entry["bytes"]:
            _wrong("E-REF-001", f"manifest/files/{name}/bytes", len(raw), entry["bytes"])
        digest = _sha256_bytes(raw)
        if digest != entry["sha256"]:
            _wrong(
                "E-REF-001",
                f"manifest/files/{name}/sha256",
                digest,
                entry["sha256"],
                remedy="Fixture bytes are pinned; silent drift is rejected.",
            )
        _verify_member_shape(entry, raw)
        members[name] = raw
    _sha256(manifest["content_digest"], "manifest/content_digest")
    return members, manifest


def _table_rows(
    members: Mapping[str, bytes], name: str, columns: Sequence[str]
) -> list[tuple[int, list[str]]]:
    header, rows = _read_tsv_bytes(members[name], name)
    if header != list(columns):
        _wrong("E-SCHEMA-001", f"{name}/header", list(columns), header)
    for offset, row in rows:
        if len(row) != len(columns):
            _wrong(
                "E-SCHEMA-001",
                f"{name}/row[{offset}]",
                f"{len(columns)} columns",
                len(row),
            )
    return rows


def _parse_node_rows(rows: Sequence[tuple[int, list[str]]]) -> tuple[PathwayNode, ...]:
    nodes: list[PathwayNode] = []
    for offset, row in rows:
        node_id, label, entity_kind, role, members_text, description = row
        try:
            members = tuple(item for item in members_text.split(",") if item)
        except AttributeError:
            _wrong("E-SCHEMA-001", f"pathway_nodes.tsv/row[{offset}]/member_genes", "comma-separated genes", members_text)
            raise AssertionError("unreachable")
        nodes.append(
            PathwayNode(
                node_id=node_id,
                label=label,
                entity_kind=entity_kind,
                role=role,
                member_genes=members,
                description=description,
            )
        )
    return tuple(nodes)


def _parse_edge_rows(rows: Sequence[tuple[int, list[str]]]) -> tuple[PathwayEdge, ...]:
    edges: list[PathwayEdge] = []
    for offset, row in rows:
        edge_id, source, target, sign, effect, is_feedback, mechanism, evidence = row
        try:
            sign_value = int(sign)
        except ValueError:
            _wrong("E-SCHEMA-001", f"pathway_edges.tsv/row[{offset}]/sign", "-1 or 1", sign)
            raise AssertionError("unreachable")
        edges.append(
            PathwayEdge(
                edge_id=edge_id,
                source=source,
                target=target,
                sign=sign_value,
                effect=effect,
                is_feedback=_bool_token(is_feedback, f"pathway_edges.tsv/row[{offset}]/is_feedback"),
                mechanism=mechanism,
                evidence=evidence,
            )
        )
    return tuple(edges)


def _parse_parameter_rows(rows: Sequence[tuple[int, list[str]]]) -> ParameterRegistry:
    parameters: list[ParameterSpec] = []
    for offset, row in rows:
        (
            name,
            unit,
            role,
            fixed_token,
            default_token,
            lower_token,
            upper_token,
            provenance_kind,
            provenance_reference,
            verified_token,
            citation_token,
        ) = row
        fixed = _bool_token(fixed_token, f"pathway_parameters.tsv/row[{offset}]/fixed")
        default_value = _float_token(default_token, f"pathway_parameters.tsv/row[{offset}]/default_value")
        lower = _float_token(lower_token, f"pathway_parameters.tsv/row[{offset}]/bounds_lower")
        upper = _float_token(upper_token, f"pathway_parameters.tsv/row[{offset}]/bounds_upper")
        if (lower is None) != (upper is None):
            _wrong(
                "E-SCHEMA-001",
                f"pathway_parameters.tsv/row[{offset}]/bounds",
                "both bounds set or both NA",
                (lower, upper),
            )
        citation = _text_or_missing(
            citation_token, f"pathway_parameters.tsv/row[{offset}]/citation"
        )
        parameters.append(
            ParameterSpec(
                name=name,
                unit=unit,
                role=role,
                fixed=fixed,
                default_value=default_value,
                bounds=None if lower is None else (lower, upper),
                provenance=ParameterProvenance(
                    kind=provenance_kind,
                    reference=provenance_reference,
                    verified=_bool_token(
                        verified_token,
                        f"pathway_parameters.tsv/row[{offset}]/provenance_verified",
                    ),
                    citation=citation,
                ),
            )
        )
    return ParameterRegistry(
        schema=PARAMETER_REGISTRY_SCHEMA,
        version=PARAMETER_REGISTRY.version,
        parameters=tuple(parameters),
    )


def _parse_coefficient_rows(
    rows: Sequence[tuple[int, list[str]]],
) -> ActivityCoefficients:
    values: dict[str, float] = {}
    for offset, row in rows:
        name, token = row
        if name not in ACTIVITY_COEFFICIENT_PARAMETERS:
            _wrong(
                "E-MAP-001",
                f"activity_coefficients.tsv/row[{offset}]/parameter",
                list(ACTIVITY_COEFFICIENT_PARAMETERS),
                name,
            )
        if name in values:
            _wrong(
                "E-MAP-001",
                "activity_coefficients.tsv/parameter",
                "unique coefficient names",
                name,
            )
        values[name] = _float_token(token, f"activity_coefficients.tsv/row[{offset}]/value")
    missing = [name for name in ACTIVITY_COEFFICIENT_PARAMETERS if name not in values]
    if missing:
        _wrong(
            "E-MAP-001",
            "activity_coefficients.tsv",
            "all declared activity coefficients",
            missing,
        )
    return ActivityCoefficients(
        intercept=values[INTERCEPT_PARAMETER],
        mutation_effects={
            gene: values[MUTATION_COEFFICIENT_PARAMETERS[gene]] for gene in HOTSPOT_GENES
        },
        expression_effects={
            gene: values[EXPRESSION_COEFFICIENT_PARAMETERS[gene]] for gene in EXPRESSION_GENES
        },
    )


@dataclass(frozen=True)
class PathwaySnapshot:
    """Pinned structure/registry snapshot parsed from the committed fixture."""

    schema: str
    nodes: tuple[PathwayNode, ...]
    edges: tuple[PathwayEdge, ...]
    parameter_registry: ParameterRegistry
    activity_coefficients: ActivityCoefficients
    manifest_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "parameter_registry": self.parameter_registry.digest,
            "activity_coefficients": self.activity_coefficients.to_dict(),
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


def load_fixture_snapshot(
    directory: str | Path = FIXTURE_DIR,
) -> PathwaySnapshot:
    """Load and drift-check the pinned pathway structure/registry snapshot."""

    members, manifest = _load_verified_members(directory)
    nodes = _parse_node_rows(_table_rows(members, "pathway_nodes.tsv", NODE_COLUMNS))
    edges = _parse_edge_rows(_table_rows(members, "pathway_edges.tsv", EDGE_COLUMNS))
    registry = _parse_parameter_rows(
        _table_rows(members, "pathway_parameters.tsv", PARAMETER_COLUMNS)
    )
    coefficients = _parse_coefficient_rows(
        _table_rows(members, "activity_coefficients.tsv", COEFFICIENT_COLUMNS)
    )
    if nodes != PATHWAY_MODULE.nodes:
        _wrong(
            "E-REF-001",
            "fixture/pathway_nodes.tsv",
            [node.to_dict() for node in PATHWAY_MODULE.nodes],
            [node.to_dict() for node in nodes],
            remedy="The fixture is a pinned snapshot of the frozen ERK module.",
        )
    if edges != PATHWAY_MODULE.edges:
        _wrong(
            "E-REF-001",
            "fixture/pathway_edges.tsv",
            [edge.to_dict() for edge in PATHWAY_MODULE.edges],
            [edge.to_dict() for edge in edges],
        )
    if registry != PARAMETER_REGISTRY:
        _wrong(
            "E-REF-001",
            "fixture/pathway_parameters.tsv",
            PARAMETER_REGISTRY.to_dict(),
            registry.to_dict(),
        )
    if coefficients != EXAMPLE_ACTIVITY_COEFFICIENTS:
        _wrong(
            "E-REF-001",
            "fixture/activity_coefficients.tsv",
            EXAMPLE_ACTIVITY_COEFFICIENTS.to_dict(),
            coefficients.to_dict(),
        )
    return PathwaySnapshot(
        schema=SNAPSHOT_SCHEMA,
        nodes=nodes,
        edges=edges,
        parameter_registry=registry,
        activity_coefficients=coefficients,
        manifest_digest=_sha256_bytes((Path(directory) / FIXTURE_MANIFEST_NAME).read_bytes()),
    )


def _parse_cell_line_rows(rows: Sequence[tuple[int, list[str]]]) -> tuple[CellLineProfile, ...]:
    profiles: list[CellLineProfile] = []
    for _offset, row in rows:
        profiles.append(
            CellLineProfile(
                depmap_id=row[0],
                ccle_name=row[1],
                tissue=row[2],
                lineage=row[3],
            )
        )
    return tuple(profiles)


def _parse_mutation_rows(rows: Sequence[tuple[int, list[str]]]) -> tuple[MutationRecord, ...]:
    mutations: list[MutationRecord] = []
    for offset, row in rows:
        cell_line, gene, protein_change, variant_classification, hotspot_token = row
        mutations.append(
            MutationRecord(
                cell_line=cell_line,
                gene=gene,
                protein_change=protein_change,
                variant_classification=variant_classification,
                declared_hotspot=_bool_token(
                    hotspot_token, f"mutations.tsv/row[{offset}]/hotspot"
                ),
            )
        )
    return tuple(mutations)


def _parse_expression_rows(rows: Sequence[tuple[int, list[str]]]) -> tuple[ExpressionRecord, ...]:
    expression: list[ExpressionRecord] = []
    for offset, row in rows:
        cell_line, gene, token = row
        expression.append(
            ExpressionRecord(
                cell_line=cell_line,
                gene=gene,
                log2_expression=_float_token(
                    token, f"expression.tsv/row[{offset}]/log2_expression"
                ),
            )
        )
    return tuple(expression)


def _parse_copy_number_rows(
    rows: Sequence[tuple[int, list[str]]],
) -> tuple[CopyNumberRecord, ...]:
    records: list[CopyNumberRecord] = []
    for offset, row in rows:
        cell_line, gene, token = row
        records.append(
            CopyNumberRecord(
                cell_line=cell_line,
                gene=gene,
                copy_number=_float_token(token, f"copy_number.tsv/row[{offset}]/copy_number"),
            )
        )
    return tuple(records)


def _fixture_content_counts(dataset: CellLineFeatureDataset) -> dict[str, int]:
    return _fixture_counts(dataset)


def load_feature_fixture(
    directory: str | Path = FIXTURE_DIR,
    *,
    expected_digest: str | None = None,
) -> CellLineFeatureDataset:
    """Load the committed cell-line feature fixture after byte verification."""

    members, manifest = _load_verified_members(directory)
    profiles = _parse_cell_line_rows(_table_rows(members, "cell_lines.tsv", CELL_LINE_COLUMNS))
    mutations = _parse_mutation_rows(_table_rows(members, "mutations.tsv", MUTATION_COLUMNS))
    expression = _parse_expression_rows(
        _table_rows(members, "expression.tsv", EXPRESSION_COLUMNS)
    )
    copy_number = _parse_copy_number_rows(
        _table_rows(members, "copy_number.tsv", COPY_NUMBER_COLUMNS)
    )
    dataset = build_cell_line_features(
        profiles, mutations, expression, copy_number
    )
    manifest_digest = _sha256_bytes(
        (Path(directory) / FIXTURE_MANIFEST_NAME).read_bytes()
    )
    dataset = CellLineFeatureDataset(
        schema=dataset.schema,
        cell_lines=dataset.cell_lines,
        features=dataset.features,
        expression_genes=dataset.expression_genes,
        copy_number_genes=dataset.copy_number_genes,
        zscore_rule=dataset.zscore_rule,
        mutation_absence_semantics=dataset.mutation_absence_semantics,
        mutation_count=dataset.mutation_count,
        hotspot_mutation_count=dataset.hotspot_mutation_count,
        fixture_manifest_digest=manifest_digest,
        content_digest=dataset.content_digest,
    )
    counts = _fixture_content_counts(dataset)
    if dict(manifest["counts"]) != counts:
        _wrong(
            "E-REF-001",
            "manifest/counts",
            counts,
            dict(manifest["counts"]),
            remedy="Manifest counts must match the parsed fixture exactly.",
        )
    if dataset.content_digest != manifest["content_digest"]:
        _wrong(
            "E-REF-001",
            "manifest/content_digest",
            dataset.content_digest,
            manifest["content_digest"],
        )
    if expected_digest is not None:
        _sha256(expected_digest, "load/expected_digest")
        if expected_digest != dataset.content_digest:
            _wrong("E-REF-001", "load/expected_digest", dataset.content_digest, expected_digest)
    return dataset


__all__ = [
    "ACTIVITY_COEFFICIENT_PARAMETERS",
    "ACTIVITY_EXPRESSION_GENES",
    "AUC_LINK_FORMULA",
    "AUC_LINK_SLOPE_PARAMETER",
    "ActivityCoefficients",
    "ActivityContribution",
    "COPY_NUMBER_COLUMNS",
    "COPY_NUMBER_GENES",
    "CREATED_AT",
    "CellLineFeatureDataset",
    "CellLineFeatures",
    "CellLineProfile",
    "CopyNumberRecord",
    "DRUG_OFFSET_PARAMETER",
    "DRUG_POTENCY_PARAMETER",
    "EDGE_COLUMNS",
    "EDGE_EFFECTS",
    "ERK_EDGE_SPECIFICATIONS",
    "EXAMPLE_ACTIVITY_COEFFICIENTS",
    "EXAMPLE_COEFFICIENT_PROVENANCE",
    "EXPRESSION_COEFFICIENT_PARAMETERS",
    "EXPRESSION_COLUMNS",
    "EXPRESSION_GENES",
    "ExpressionRecord",
    "FEATURE_DATASET_SCHEMA",
    "FEEDBACK_PARAMETER",
    "FIXTURE_ATTRIBUTION",
    "FIXTURE_DIR",
    "FIXTURE_ID",
    "FIXTURE_LICENSE_ID",
    "FIXTURE_LICENSE_URI",
    "FIXTURE_MANIFEST_NAME",
    "FIXTURE_SCHEMA",
    "FIXTURE_ROOT",
    "FIXTURE_VERSION",
    "FORBIDDEN_CLAIMS",
    "HOTSPOT_CODONS",
    "HOTSPOT_GENES",
    "HOTSPOT_VARIANTS",
    "INTERCEPT_PARAMETER",
    "KINETIC_PARAMETERS",
    "MUTATION_ABSENCE_SEMANTICS",
    "MUTATION_COEFFICIENT_PARAMETERS",
    "MUTATION_COLUMNS",
    "MODULE_ID",
    "MODULE_LABEL",
    "MODULE_VERSION",
    "MutationRecord",
    "NODE_COLUMNS",
    "NODE_IDS",
    "NODE_KINDS",
    "NODE_ROLES",
    "PARAMETER_COLUMNS",
    "PARAMETER_REGISTRY",
    "PARAMETER_REGISTRY_SCHEMA",
    "PARAMETER_ROLES",
    "PARAMETER_UNITS",
    "PATHWAY_MODULE",
    "PATHWAY_MODULE_SCHEMA",
    "ParameterProvenance",
    "ParameterRegistry",
    "ParameterSpec",
    "PathwayActivity",
    "PathwayEdge",
    "PathwayModule",
    "PathwayNode",
    "PathwayScope",
    "PathwaySnapshot",
    "REPO_ROOT",
    "ROLE_UNITS",
    "SNAPSHOT_SCHEMA",
    "ZSCORE_RULE",
    "ZSCORE_ZERO_VARIANCE_POLICY",
    "auc_link",
    "build_cell_line_features",
    "compute_expression_zscores",
    "is_hotspot_variant",
    "load_feature_fixture",
    "load_fixture_snapshot",
    "parse_protein_change",
    "pathway_activity",
    "write_synthetic_fixture",
]
