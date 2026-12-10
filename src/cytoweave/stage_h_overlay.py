"""Stage H-3a: independent kinetic overlay schema, strict loader and registry.

The overlay is a *separate, versioned data object* from the fixed structural
fixtures (design ``docs/design/stage-h-executable-pathways.md`` §5, §10.4).  It
never changes the structural snapshot digest, and a structural record is never
kinetic evidence.  This module only loads, validates and indexes overlays; it
does not assemble or execute a pathway module (that is H-3b), it never touches
the network and it never evaluates an expression.

Schema (``cytoweave.stage_h.kinetic_overlay/v1``)
------------------------------------------------
Top level (every field is required and unknown fields are rejected)::

    {
      "schema": "cytoweave.stage_h.kinetic_overlay/v1",
      "overlay_id": <non-empty NFC id>,
      "version": <"MAJOR.MINOR.PATCH">,
      "source_release": <structural snapshot release, e.g. "98">,
      "variable_unit": <concentration unit, e.g. "mM">,
      "time_unit": <time unit, e.g. "s">,
      "state_ids": [<dynamic state ids, exactly the declared slice states>],
      "reactions": [<reaction kinetics record>...],
      "parameters": [<parameter record>...],
      "assumptions": [<non-empty text>...],
      "provenance": {<declared-synthetic / license / digest record>}
    }

A reaction record carries ``reaction_id``, ``source``, ``source_version``,
``direction``, ``rhea_id``, ``rate_dag`` (the ``RateDAG.to_dict()`` structure,
reconstructed with the strict :meth:`cytoweave.rates.RateDAG.from_dict`),
``parameter_ids`` and ``assumption``.  A parameter record carries ``id``,
``value``, ``unit``, ``role`` (``rate_constant``, ``km``, ``hill_exponent`` or
``buffer``), ``target_reaction`` (a reaction id or ``"shared"``),
``evidence_class`` (``declared_synthetic``, ``literature_measured`` or
``curated_literature``), ``references``, ``conditions``, ``review_status`` and
``notes``.

Validation contract
-------------------
* the JSON document is parsed strictly: duplicate object keys at any depth,
  unknown fields, non-NFC strings/keys, invalid unicode, integer magnitudes
  above the JSON safe range and non-finite numbers are rejected;
* coverage is exact: every expected executable reaction of the fixed human
  HK -> GPI -> PFK slice is covered exactly once, and an unexpected or missing
  reaction is rejected;
* units are explicit and never converted silently: parameter/state/output units
  are inferred through the rate DAG and compared with the declared
  ``variable_unit``/``time_unit``; a rate constant must carry exactly one
  inverse time dimension, a ``km``/``buffer`` must use the declared variable
  unit scale, a Hill exponent must be dimensionless, and a rate DAG must
  produce the declared rate unit ``variable_unit/time_unit`` (``mM/s`` here);
* kinetic values are strictly positive and finite; a Hill exponent is positive;
* the DAG may reference only declared overlay parameters and declared state
  ids; ``input``/``context``/``time`` references are rejected for this slice;
* evidence is classified: every parameter declares an evidence class and
  locatable references; literature references need a PMID/DOI plus
  isoform/species/conditions; a ``declared_synthetic`` value must be flagged in
  the overlay provenance/assumptions and may not cite a reference as a
  measurement; no article text is accepted or redistributed.

Codes: ``E-OVERLAY-001`` (schema/coverage/unknown-field/domain),
``E-EVIDENCE-001`` (evidence provenance/disclaimer), ``E-UNIT-001``
(unparseable/undeclared unit), ``E-UNIT-002`` (inconsistent or implicitly
converted unit), ``E-DIRECTION-001`` (direction ambiguity/mismatch) and
``E-NUM-001`` (non-finite number).  Structural ``RateDAG`` errors keep their
own registered codes (e.g. ``E-REF-001`` for a DAG cycle).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, NoReturn

from .errors import contract_error, freeze_value
from .rates import RateDAG
from .units import Unit, UnitParseError, parse_unit

__all__ = [
    "ACCEPTED_DIRECTIONS",
    "BUFFER_PARAMETER_IDS",
    "CONDITION_STATUSES",
    "DIRECTION_FORWARD",
    "EVIDENCE_CLASSES",
    "FIXTURE_OVERLAY_DIGEST",
    "OverlayKey",
    "OverlayParameter",
    "OverlayRegistry",
    "PARAMETER_ROLES",
    "REVIEW_STATUSES",
    "ReactionKinetics",
    "SCHEMA",
    "STAGE_H_EXECUTABLE_REACTIONS",
    "STAGE_H_LITERATURE_PMIDS",
    "STAGE_H_STATE_IDS",
    "StageHKineticOverlay",
    "ExpectedReaction",
    "load_overlay",
    "validate_overlay",
]

#: Schema identifier embedded in the overlay document.
SCHEMA = "cytoweave.stage_h.kinetic_overlay/v1"

#: Fixed structural release of the H-2 human glycolysis fixtures.
PLANNED_SOURCE_RELEASE = "98"

#: Forward (left-to-right) direction is the only executable direction here.
DIRECTION_FORWARD = "left-to-right"
ACCEPTED_DIRECTIONS = frozenset({DIRECTION_FORWARD})

#: Dynamic states of the HK -> GPI -> PFK cytosol slice.  Buffered currency
#: pools (ATP/ADP/AMP/Pi) are *parameters*, never states.
STAGE_H_STATE_IDS: tuple[str, ...] = ("Glc", "G6P", "F6P", "F16BP")

#: Buffered concentration parameters owned by the overlay and consumed by H-3b.
BUFFER_PARAMETER_IDS: tuple[str, ...] = (
    "buffer_ATP",
    "buffer_ADP",
    "buffer_AMP",
    "buffer_Pi",
)

#: Evidence classes allowed for any overlay parameter.
EVIDENCE_CLASSES = frozenset({"declared_synthetic", "literature_measured", "curated_literature"})

#: Parameter roles and their unit expectations.
PARAMETER_ROLES = frozenset({"rate_constant", "km", "hill_exponent", "buffer"})

#: Allowed parameter review states (design §10.4).
REVIEW_STATUSES = frozenset(
    {"declared_synthetic_pending_maintainer_review", "maintainer_reviewed"}
)

#: Allowed condition-status labels for parameter evidence.
CONDITION_STATUSES = frozenset(
    {
        "synthetic_demo_no_assay_conditions",
        "measured",
        "partially_measured",
        "not_extracted",
    }
)

#: H-2 regulation-evidence PMIDs that a regulation hypothesis must cite as
#: metadata (never as a parameter value).
STAGE_H_LITERATURE_PMIDS: tuple[int, ...] = (9493266, 10387081, 33141153, 39183237)

#: Immutable set of source files whose digests the overlay records.
_SOURCE_DIGEST_KEYS = frozenset(
    {"snapshot.json", "reactome_snapshot.json", "rhea_snapshot.json", "regulation_evidence.json"}
)

_SAFE_INTEGER_LIMIT = 2**53 - 1
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SEMVER = re.compile(r"^\d+\.\d+\.\d+$")
_CONDITIONS_CONCENTRATION = parse_unit("mM").dimensions
_CONDITIONS_TIME = parse_unit("s").dimensions
_DIMENSIONLESS = parse_unit("1")


# ---------------------------------------------------------------------------
# Diagnostics


def _fail(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> NoReturn:
    raise contract_error(
        code,
        path,
        expected,
        actual,
        stage="schema",
        blocking_scope="schema",
        remedy=remedy,
    )


def _token(value: Any) -> str:
    return str(value).translate(str.maketrans({"~": "~0", "/": "~1"}))


def _child(path: str, token: Any) -> str:
    return f"{path}/{_token(token)}"


def _check_text(value: str, path: str, role: str) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        _fail(
            "E-OVERLAY-001",
            path,
            f"a valid UTF-8 {role}",
            "invalid unicode or a lone surrogate",
            remedy="Text must be valid Unicode; escaped surrogates are never normalized.",
        )
    if not unicodedata.is_normalized("NFC", value):
        _fail(
            "E-OVERLAY-001",
            path,
            f"an NFC-normalized {role}",
            value,
            remedy="Normalize the overlay text to Unicode NFC before committing it.",
        )


def _require_id(value: Any, path: str, what: str = "identifier") -> str:
    if not isinstance(value, str) or not value:
        _fail("E-OVERLAY-001", path, f"a non-empty {what}", value)
    _check_text(value, path, what)
    return value


def _require_string(value: Any, path: str, what: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        _fail("E-OVERLAY-001", path, f"a string {what}", type(value).__name__)
    _check_text(value, path, what)
    if not allow_empty and not value.strip():
        _fail("E-OVERLAY-001", path, f"a non-empty {what}", value)
    return value


def _require_bool(value: Any, path: str, what: str) -> bool:
    if not isinstance(value, bool):
        _fail("E-OVERLAY-001", path, f"a boolean {what}", type(value).__name__)
    return value


def _require_int(value: Any, path: str, what: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail("E-OVERLAY-001", path, f"an integer {what}", type(value).__name__)
    if positive and value <= 0:
        _fail("E-OVERLAY-001", path, f"a positive integer {what}", value)
    return value


def _require_number(
    value: Any, path: str, what: str, *, positive: bool = False, nonnegative: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail("E-OVERLAY-001", path, f"a finite numeric {what}", type(value).__name__)
    try:
        result = float(value)
    except OverflowError:
        _fail("E-NUM-001", path, f"a representable finite numeric {what}", value)
    if not math.isfinite(result):
        _fail("E-NUM-001", path, f"a finite numeric {what}", value)
    if positive and result <= 0:
        _fail("E-OVERLAY-001", path, f"a strictly positive {what}", value)
    if nonnegative and result < 0:
        _fail("E-OVERLAY-001", path, f"a non-negative {what}", value)
    return result


def _require_array(value: Any, path: str, what: str, *, non_empty: bool = False) -> Sequence[Any]:
    # Raw JSON arrays arrive as ``list``; frozen provenance stores them as
    # ``tuple``.  Both are the JSON array shape and both are accepted here.
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, (list, tuple)):
        _fail("E-OVERLAY-001", path, f"a JSON array of {what}", type(value).__name__)
    if non_empty and not value:
        _fail("E-OVERLAY-001", path, f"a non-empty array of {what}", value)
    return value


def _require_object(
    value: Any,
    path: str,
    allowed: frozenset[str] | set[str] | tuple[str, ...],
    required: Iterable[str],
    what: str,
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail("E-OVERLAY-001", path, f"a JSON object for {what}", type(value).__name__)
    allowed_set = frozenset(allowed)
    unknown = sorted(str(key) for key in value if key not in allowed_set)
    if unknown:
        _fail(
            "E-OVERLAY-001",
            _child(path, unknown[0]),
            f"one of {sorted(allowed_set)}",
            f"unknown {what} field",
            remedy="Unknown fields are rejected; they are never dropped and re-digested.",
        )
    missing = sorted(str(key) for key in required if key not in value)
    if missing:
        _fail(
            "E-OVERLAY-001",
            _child(path, missing[0]),
            "a required field (null does not satisfy a required field)",
            "missing",
        )
    return value


# ---------------------------------------------------------------------------
# Strict JSON


class _StrictJSONError(Exception):
    """Base class for the strict JSON scalar/tree prechecks."""


class _DuplicateKey(_StrictJSONError):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


class _NonFiniteNumber(_StrictJSONError):
    def __init__(self, token: str) -> None:
        super().__init__(token)
        self.token = token


class _UnsafeInteger(_StrictJSONError):
    def __init__(self, value: int) -> None:
        super().__init__(value)
        self.value = value


def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey(key)
        result[key] = value
    return result


def _parse_constant(token: str) -> Any:
    raise _NonFiniteNumber(token)


def _parse_int(text: str) -> int:
    value = int(text)
    if abs(value) > _SAFE_INTEGER_LIMIT:
        raise _UnsafeInteger(value)
    return value


def _parse_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise _NonFiniteNumber(text)
    return value


def _walk_strings(value: Any, path: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = _child(path, key)
            _check_text(key, child, "mapping key")
            _walk_strings(item, child)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _walk_strings(item, _child(path, index))
    elif isinstance(value, str):
        _check_text(value, path, "JSON string")


def _strict_loads(text: str) -> Any:
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_pairs_hook,
            parse_constant=_parse_constant,
            parse_int=_parse_int,
            parse_float=_parse_float,
        )
    except _DuplicateKey as exc:
        _fail(
            "E-OVERLAY-001",
            "/",
            "a unique object key at every nesting level",
            f"duplicate key {exc.key!r}",
            remedy="Duplicate keys are ambiguous; the loader never keeps the last value.",
        )
    except _NonFiniteNumber as exc:
        _fail("E-NUM-001", "/", "finite JSON numbers", f"non-finite token {exc.token!r}")
    except _UnsafeInteger as exc:
        _fail(
            "E-OVERLAY-001",
            "/",
            f"an integer within the JSON safe range abs(n) <= {_SAFE_INTEGER_LIMIT}",
            exc.value,
            remedy="Unsafe integers are rejected rather than silently rounded.",
        )
    except json.JSONDecodeError as exc:
        _fail(
            "E-OVERLAY-001",
            "/",
            "a valid UTF-8 JSON document",
            f"line {exc.lineno} column {exc.colno}",
            remedy="The loader reports malformed JSON instead of attempting a repair.",
        )
    except RecursionError:
        _fail("E-OVERLAY-001", "/", "a JSON document within the supported nesting depth", "too deeply nested")
    except ValueError as exc:  # e.g. the interpreter's integer-string digit limit
        _fail("E-OVERLAY-001", "/", "a valid UTF-8 JSON document", type(exc).__name__, remedy=str(exc))
    _walk_strings(payload, "")
    return payload


# ---------------------------------------------------------------------------
# Canonical serialization / digest


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Frozen overlay records


@dataclass(frozen=True, slots=True)
class OverlayParameter:
    """One kinetic parameter, buffer level or exponent of an overlay.

    ``target_reaction`` is a reaction id, or ``"shared"`` for a buffered pool
    that is not owned by a single rate law.  The value is either a declared
    synthetic demonstration value or a literature-cited/curated value; it is
    never silently mixed with structural database evidence.
    """

    id: str
    value: float
    unit: str
    role: str
    target_reaction: str
    evidence_class: str
    references: tuple[Mapping[str, Any], ...] = ()
    conditions: Mapping[str, Any] = field(default_factory=dict)
    review_status: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        _require_id(self.id, "/id")
        _require_string(self.unit, "/unit", "explicit unit expression")
        _require_id(self.role, "/role", "parameter role")
        if self.role not in PARAMETER_ROLES:
            _fail("E-OVERLAY-001", "/role", f"one of {sorted(PARAMETER_ROLES)}", self.role)
        _require_id(self.target_reaction, "/target_reaction", "target reaction id or 'shared'")
        _require_id(self.evidence_class, "/evidence_class", "evidence class")
        if self.evidence_class not in EVIDENCE_CLASSES:
            _fail("E-EVIDENCE-001", "/evidence_class", f"one of {sorted(EVIDENCE_CLASSES)}", self.evidence_class)
        _require_string(self.review_status, "/review_status", "review status")
        _require_string(self.notes, "/notes", "parameter note")
        value = _require_number(self.value, "/value", "parameter value", positive=True)
        references = tuple(self.references)
        if any(not isinstance(item, Mapping) for item in references):
            _fail("E-OVERLAY-001", "/references", "reference objects", self.references)
        if not isinstance(self.conditions, Mapping):
            _fail("E-OVERLAY-001", "/conditions", "a conditions object", type(self.conditions).__name__)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "references", tuple(freeze_value(item) for item in references))
        object.__setattr__(self, "conditions", freeze_value(self.conditions))

    def to_dict(self) -> dict[str, Any]:
        references = sorted((_jsonable(item) for item in self.references), key=_canonical_json)
        return {
            "id": self.id,
            "value": self.value,
            "unit": self.unit,
            "role": self.role,
            "target_reaction": self.target_reaction,
            "evidence_class": self.evidence_class,
            "references": references,
            "conditions": _jsonable(self.conditions),
            "review_status": self.review_status,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class ReactionKinetics:
    """One executable reaction's kinetic rate law plus its coverage metadata."""

    reaction_id: str
    source: str
    source_version: str
    direction: str
    rate_dag: RateDAG
    parameter_ids: tuple[str, ...]
    assumption: str
    rhea_id: str = ""

    def __post_init__(self) -> None:
        _require_id(self.reaction_id, "/reaction_id", "reaction id")
        _require_id(self.source, "/source", "source name")
        _require_id(self.source_version, "/source_version", "versioned source record id")
        _require_id(self.direction, "/direction", "reaction direction")
        _require_string(self.assumption, "/assumption", "reaction assumption")
        if self.rhea_id:
            _require_id(self.rhea_id, "/rhea_id", "Rhea directional reaction id")
        if not isinstance(self.rate_dag, RateDAG):
            _fail("E-OVERLAY-001", "/rate_dag", "a RateDAG", type(self.rate_dag).__name__)
        parameter_ids = tuple(self.parameter_ids)
        if any(not isinstance(item, str) or not item for item in parameter_ids):
            _fail("E-OVERLAY-001", "/parameter_ids", "non-empty parameter ids", self.parameter_ids)
        if len(set(parameter_ids)) != len(parameter_ids):
            _fail("E-OVERLAY-001", "/parameter_ids", "unique parameter ids", tuple(parameter_ids))
        object.__setattr__(self, "parameter_ids", tuple(sorted(parameter_ids)))

    @property
    def referenced_parameter_ids(self) -> tuple[str, ...]:
        """Parameters referenced by node names or Hill ``K``/``n``/``V`` names."""

        names = {
            node.params["name"]
            for node in self.rate_dag.nodes
            if node.op == "parameter"
        }
        for node in self.rate_dag.nodes:
            if node.op in {"hill_activate", "hill_repress"}:
                for key in ("K", "n", "V"):
                    value = node.params.get(key)
                    if isinstance(value, str):
                        names.add(value)
        return tuple(sorted(names))

    @property
    def referenced_state_ids(self) -> tuple[str, ...]:
        return tuple(sorted(node.params["name"] for node in self.rate_dag.nodes if node.op == "state"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "reaction_id": self.reaction_id,
            "source": self.source,
            "source_version": self.source_version,
            "direction": self.direction,
            "rhea_id": self.rhea_id,
            "rate_dag": self.rate_dag.to_dict(),
            "parameter_ids": list(self.parameter_ids),
            "assumption": self.assumption,
        }

    @property
    def digest(self) -> str:
        return _sha256(_canonical_json(self.to_dict()))


@dataclass(frozen=True, slots=True)
class StageHKineticOverlay:
    """A validated, versioned kinetic overlay for the fixed human slice."""

    overlay_id: str
    version: str
    source_release: str
    variable_unit: str
    time_unit: str
    reactions: tuple[ReactionKinetics, ...]
    parameters: tuple[OverlayParameter, ...]
    assumptions: tuple[str, ...]
    provenance: Mapping[str, Any]
    state_ids: tuple[str, ...] = STAGE_H_STATE_IDS

    def __post_init__(self) -> None:
        _require_id(self.overlay_id, "/overlay_id", "overlay id")
        _require_string(self.version, "/version", "overlay version")
        if not _SEMVER.match(self.version):
            _fail("E-OVERLAY-001", "/version", "a MAJOR.MINOR.PATCH version", self.version)
        _require_id(self.source_release, "/source_release", "source release")
        _require_string(self.variable_unit, "/variable_unit", "variable unit")
        _require_string(self.time_unit, "/time_unit", "time unit")
        reactions = tuple(self.reactions)
        parameters = tuple(self.parameters)
        assumptions = tuple(self.assumptions)
        state_ids = tuple(self.state_ids)
        if not reactions or any(not isinstance(item, ReactionKinetics) for item in reactions):
            _fail("E-OVERLAY-001", "/reactions", "non-empty ReactionKinetics records", self.reactions)
        if not parameters or any(not isinstance(item, OverlayParameter) for item in parameters):
            _fail("E-OVERLAY-001", "/parameters", "non-empty OverlayParameter records", self.parameters)
        if not assumptions or any(not isinstance(item, str) or not item.strip() for item in assumptions):
            _fail("E-OVERLAY-001", "/assumptions", "non-empty assumption strings", self.assumptions)
        if not state_ids or any(not isinstance(item, str) or not item for item in state_ids):
            _fail("E-OVERLAY-001", "/state_ids", "non-empty state id strings", self.state_ids)
        if len(set(state_ids)) != len(state_ids):
            _fail("E-OVERLAY-001", "/state_ids", "unique state ids", state_ids)
        reaction_ids = [item.reaction_id for item in reactions]
        if len(set(reaction_ids)) != len(reaction_ids):
            _fail("E-OVERLAY-001", "/reactions", "one kinetics record per reaction id", sorted(reaction_ids))
        parameter_ids = [item.id for item in parameters]
        if len(set(parameter_ids)) != len(parameter_ids):
            _fail("E-OVERLAY-001", "/parameters", "unique parameter ids", sorted(parameter_ids))
        if not isinstance(self.provenance, Mapping):
            _fail("E-OVERLAY-001", "/provenance", "a provenance object", type(self.provenance).__name__)
        object.__setattr__(self, "reactions", reactions)
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "assumptions", assumptions)
        object.__setattr__(self, "state_ids", state_ids)
        object.__setattr__(self, "provenance", freeze_value(self.provenance))

    # -- accessors ---------------------------------------------------------

    def parameter(self, parameter_id: str) -> OverlayParameter:
        for item in self.parameters:
            if item.id == parameter_id:
                return item
        _fail("E-OVERLAY-001", "/parameters", "a declared parameter id", parameter_id)

    def reaction(self, reaction_id: str) -> ReactionKinetics:
        for item in self.reactions:
            if item.reaction_id == reaction_id:
                return item
        _fail("E-OVERLAY-001", "/reactions", "a covered reaction id", reaction_id)

    @property
    def buffer_parameter_ids(self) -> tuple[str, ...]:
        return tuple(sorted(item.id for item in self.parameters if item.role == "buffer"))

    @property
    def rate_unit(self) -> Unit:
        return parse_unit(self.variable_unit) / parse_unit(self.time_unit)

    @property
    def digest(self) -> str:
        return _sha256(_canonical_json(self.to_dict()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "overlay_id": self.overlay_id,
            "version": self.version,
            "source_release": self.source_release,
            "variable_unit": self.variable_unit,
            "time_unit": self.time_unit,
            "state_ids": list(self.state_ids),
            "reactions": [
                item.to_dict() for item in sorted(self.reactions, key=lambda entry: entry.reaction_id)
            ],
            "parameters": [
                item.to_dict() for item in sorted(self.parameters, key=lambda entry: entry.id)
            ],
            "assumptions": list(self.assumptions),
            "provenance": _jsonable(self.provenance),
        }


@dataclass(frozen=True, slots=True)
class ExpectedReaction:
    """One executable reaction the overlay must cover exactly once."""

    source: str
    release: str
    reaction_id: str
    source_version: str
    direction: str
    rhea_id: str

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.source, self.release, self.reaction_id, self.direction)


#: The fixed executable coverage of the H-2 human HK -> GPI -> PFK slice.
STAGE_H_EXECUTABLE_REACTIONS: tuple[ExpectedReaction, ...] = (
    ExpectedReaction(
        source="Reactome",
        release=PLANNED_SOURCE_RELEASE,
        reaction_id="R-HSA-70420",
        source_version="R-HSA-70420.7",
        direction=DIRECTION_FORWARD,
        rhea_id="RHEA:17826",
    ),
    ExpectedReaction(
        source="Reactome",
        release=PLANNED_SOURCE_RELEASE,
        reaction_id="R-HSA-70471",
        source_version="R-HSA-70471.6",
        direction=DIRECTION_FORWARD,
        rhea_id="RHEA:11817",
    ),
    ExpectedReaction(
        source="Reactome",
        release=PLANNED_SOURCE_RELEASE,
        reaction_id="R-HSA-70467",
        source_version="R-HSA-70467.8",
        direction=DIRECTION_FORWARD,
        rhea_id="RHEA:16110",
    ),
)


@dataclass(frozen=True, slots=True)
class OverlayKey:
    """Registry key ``(source, release, reaction_id, direction)``."""

    source: str
    release: str
    reaction_id: str
    direction: str


# ---------------------------------------------------------------------------
# Reader (shape only; semantic validation lives in validate_overlay)


_REACTION_FIELDS = frozenset(
    {
        "reaction_id",
        "source",
        "source_version",
        "direction",
        "rhea_id",
        "rate_dag",
        "parameter_ids",
        "assumption",
    }
)
_PARAMETER_FIELDS = frozenset(
    {
        "id",
        "value",
        "unit",
        "role",
        "target_reaction",
        "evidence_class",
        "references",
        "conditions",
        "review_status",
        "notes",
    }
)
_PROVENANCE_FIELDS = frozenset(
    {
        "author",
        "created_at",
        "declared_synthetic",
        "declared_synthetic_statement",
        "fixture",
        "licensing",
        "literature_pmids",
        "review_status",
        "source_digests",
    }
)
_LICENSING_FIELDS = frozenset(
    {"article_text_redistributed", "parameters_redistributed", "statement"}
)
_REFERENCE_FIELDS = frozenset(
    {
        "pmid",
        "doi",
        "title",
        "journal",
        "year",
        "locator",
        "isoform",
        "species",
        "conditions",
        "metadata_only",
        "note",
    }
)
_CONDITION_FIELDS = frozenset(
    {
        "condition_status",
        "system",
        "temperature",
        "ph",
        "assay_buffer",
        "condition_completeness",
        "notes",
    }
)


def _read_reaction(value: Any, index: int) -> ReactionKinetics:
    path = f"/reactions/{index}"
    record = _require_object(
        value,
        path,
        _REACTION_FIELDS,
        ("reaction_id", "source", "source_version", "direction", "rhea_id", "rate_dag", "parameter_ids", "assumption"),
        "reaction kinetics",
    )
    rate_dag_payload = record["rate_dag"]
    if not isinstance(rate_dag_payload, Mapping):
        _fail("E-OVERLAY-001", path + "/rate_dag", "a RateDAG object", type(rate_dag_payload).__name__)
    rate_dag = RateDAG.from_dict(rate_dag_payload)
    parameter_ids_payload = _require_array(record["parameter_ids"], path + "/parameter_ids", "parameter ids", non_empty=True)
    parameter_ids = tuple(
        _require_id(item, _child(path + "/parameter_ids", position), "parameter id")
        for position, item in enumerate(parameter_ids_payload)
    )
    return ReactionKinetics(
        reaction_id=_require_id(record["reaction_id"], path + "/reaction_id", "reaction id"),
        source=_require_id(record["source"], path + "/source", "source name"),
        source_version=_require_id(record["source_version"], path + "/source_version", "versioned source id"),
        direction=_require_id(record["direction"], path + "/direction", "direction"),
        rhea_id=_require_id(record["rhea_id"], path + "/rhea_id", "Rhea directional id"),
        rate_dag=rate_dag,
        parameter_ids=parameter_ids,
        assumption=_require_string(record["assumption"], path + "/assumption", "reaction assumption"),
    )


def _read_parameter(value: Any, index: int) -> OverlayParameter:
    path = f"/parameters/{index}"
    record = _require_object(
        value,
        path,
        _PARAMETER_FIELDS,
        tuple(sorted(_PARAMETER_FIELDS)),
        "overlay parameter",
    )
    references_payload = _require_array(record["references"], path + "/references", "reference objects")
    references = []
    for position, item in enumerate(references_payload):
        if not isinstance(item, Mapping):
            _fail("E-OVERLAY-001", _child(path + "/references", position), "a reference object", type(item).__name__)
        references.append(item)
    conditions = record["conditions"]
    if not isinstance(conditions, Mapping):
        _fail("E-OVERLAY-001", path + "/conditions", "a conditions object", type(conditions).__name__)
    return OverlayParameter(
        id=_require_id(record["id"], path + "/id", "parameter id"),
        value=_require_number(record["value"], path + "/value", "parameter value", positive=True),
        unit=_require_string(record["unit"], path + "/unit", "explicit unit expression"),
        role=_require_id(record["role"], path + "/role", "parameter role"),
        target_reaction=_require_id(record["target_reaction"], path + "/target_reaction", "target reaction id"),
        evidence_class=_require_id(record["evidence_class"], path + "/evidence_class", "evidence class"),
        references=tuple(references),
        conditions=conditions,
        review_status=_require_string(record["review_status"], path + "/review_status", "review status"),
        notes=_require_string(record["notes"], path + "/notes", "parameter note"),
    )


def _read_provenance(value: Any) -> Mapping[str, Any]:
    path = "/provenance"
    record = _require_object(value, path, _PROVENANCE_FIELDS, tuple(sorted(_PROVENANCE_FIELDS)), "overlay provenance")
    licensing = _require_object(
        record["licensing"],
        path + "/licensing",
        _LICENSING_FIELDS,
        tuple(sorted(_LICENSING_FIELDS)),
        "licensing",
    )
    _require_bool(licensing["article_text_redistributed"], path + "/licensing/article_text_redistributed", "license flag")
    _require_string(licensing["parameters_redistributed"], path + "/licensing/parameters_redistributed", "license statement")
    _require_string(licensing["statement"], path + "/licensing/statement", "license statement")
    pmids_payload = _require_array(record["literature_pmids"], path + "/literature_pmids", "PMIDs", non_empty=True)
    pmids = tuple(
        _require_int(item, _child(path + "/literature_pmids", position), "PMID", positive=True)
        for position, item in enumerate(pmids_payload)
    )
    digests = _require_object(
        record["source_digests"],
        path + "/source_digests",
        _SOURCE_DIGEST_KEYS,
        tuple(sorted(_SOURCE_DIGEST_KEYS)),
        "source digests",
    )
    for key in sorted(_SOURCE_DIGEST_KEYS):
        digest = _require_string(digests[key], _child(path + "/source_digests", key), "SHA-256 digest")
        if not _HEX64.match(digest):
            _fail("E-OVERLAY-001", _child(path + "/source_digests", key), "a lowercase SHA-256 hex digest", digest)
    return freeze_value(
        {
            "author": _require_string(record["author"], path + "/author", "author"),
            "created_at": _require_string(record["created_at"], path + "/created_at", "creation date"),
            "declared_synthetic": _require_bool(
                record["declared_synthetic"], path + "/declared_synthetic", "declared-synthetic flag"
            ),
            "declared_synthetic_statement": _require_string(
                record["declared_synthetic_statement"], path + "/declared_synthetic_statement", "declaration statement"
            ),
            "fixture": _require_string(record["fixture"], path + "/fixture", "fixture path"),
            "licensing": dict(licensing),
            "literature_pmids": list(pmids),
            "review_status": _require_string(record["review_status"], path + "/review_status", "review status"),
            "source_digests": dict(digests),
        }
    )


def _read_overlay(payload: Any) -> StageHKineticOverlay:
    record = _require_object(
        payload,
        "",
        (
            "schema",
            "overlay_id",
            "version",
            "source_release",
            "variable_unit",
            "time_unit",
            "state_ids",
            "reactions",
            "parameters",
            "assumptions",
            "provenance",
        ),
        (
            "schema",
            "overlay_id",
            "version",
            "source_release",
            "variable_unit",
            "time_unit",
            "state_ids",
            "reactions",
            "parameters",
            "assumptions",
            "provenance",
        ),
        "kinetic overlay",
    )
    schema = _require_string(record["schema"], "/schema", "schema identifier")
    if schema != SCHEMA:
        _fail("E-OVERLAY-001", "/schema", f"{SCHEMA!r}", schema)
    state_ids_payload = _require_array(record["state_ids"], "/state_ids", "state ids", non_empty=True)
    state_ids = tuple(
        _require_id(item, _child("/state_ids", position), "state id")
        for position, item in enumerate(state_ids_payload)
    )
    reactions_payload = _require_array(record["reactions"], "/reactions", "reaction records", non_empty=True)
    parameters_payload = _require_array(record["parameters"], "/parameters", "parameter records", non_empty=True)
    assumptions_payload = _require_array(record["assumptions"], "/assumptions", "assumption strings", non_empty=True)
    assumptions = tuple(
        _require_string(item, _child("/assumptions", position), "assumption")
        for position, item in enumerate(assumptions_payload)
    )
    return StageHKineticOverlay(
        overlay_id=_require_id(record["overlay_id"], "/overlay_id", "overlay id"),
        version=_require_string(record["version"], "/version", "overlay version"),
        source_release=_require_id(record["source_release"], "/source_release", "source release"),
        variable_unit=_require_string(record["variable_unit"], "/variable_unit", "variable unit"),
        time_unit=_require_string(record["time_unit"], "/time_unit", "time unit"),
        reactions=tuple(_read_reaction(item, index) for index, item in enumerate(reactions_payload)),
        parameters=tuple(_read_parameter(item, index) for index, item in enumerate(parameters_payload)),
        assumptions=assumptions,
        provenance=_read_provenance(record["provenance"]),
        state_ids=state_ids,
    )


# ---------------------------------------------------------------------------
# Unit algebra helpers


def _parse_unit(expression: Any, path: str) -> Unit:
    try:
        return parse_unit(expression)
    except (UnitParseError, TypeError, ValueError) as exc:
        _fail(
            "E-UNIT-001",
            path,
            "a recognised explicit unit expression",
            expression,
            remedy=str(exc),
        )


def _same_unit(left: Unit, right: Unit) -> bool:
    if left.dimensions != right.dimensions:
        return False
    return math.isclose(left.scale, right.scale, rel_tol=1e-12, abs_tol=0.0)


def _dimensionless(unit: Unit) -> bool:
    return not unit.dimensions and math.isclose(unit.scale, 1.0, rel_tol=1e-12, abs_tol=0.0)


def _same_dimensions(left: Unit, right: Unit) -> bool:
    return left.dimensions == right.dimensions


def _dimension_map(unit: Unit) -> dict[str, Fraction]:
    return {str(key): value for key, value in unit.dimensions}


def _require_same_unit(left: Unit, right: Unit, path: str, expected: str, actual: str) -> None:
    if not _same_unit(left, right):
        _fail(
            "E-UNIT-002",
            path,
            expected,
            {"left": left.canonical, "right": right.canonical},
            remedy=f"Explicit conversions only: {actual}. The loader never converts units implicitly.",
        )


# ---------------------------------------------------------------------------
# DAG unit inference


def _infer_dag_units(
    reaction: ReactionKinetics,
    reaction_index: int,
    parameters: Mapping[str, OverlayParameter],
    state_ids: tuple[str, ...],
    variable_unit: Unit,
    time_unit: Unit,
) -> dict[str, Unit]:
    """Infer every node unit and require the DAG output to be ``variable/time``."""

    dag = reaction.rate_dag
    base = f"/reactions/{reaction_index}/rate_dag"
    node_map = {node.id: node for node in dag.nodes}
    inferred: dict[str, Unit] = {}
    visiting: set[str] = set()

    def resolve(node_id: str) -> Unit:
        if node_id in inferred:
            return inferred[node_id]
        if node_id in visiting:  # pragma: no cover - RateDAG already guarantees acyclicity
            _fail("E-OVERLAY-001", base + "/nodes", "an acyclic rate DAG", node_id)
        visiting.add(node_id)
        node = node_map[node_id]
        path = _child(base + "/nodes", node_id)
        declared = _parse_unit(
            node.unit,
            path + "/unit",
        )
        dependencies = [resolve(dependency) for dependency in node.dependencies]
        op = node.op
        if op == "constant":
            result = declared
        elif op == "parameter":
            name = node.params["name"]
            parameter = parameters.get(name)
            if parameter is None:
                _fail(
                    "E-OVERLAY-001",
                    path + "/params/name",
                    "a declared overlay parameter id",
                    name,
                    remedy="Rate DAGs may reference only declared overlay parameters and state ids.",
                )
            result = _parse_unit(parameter.unit, _child("/parameters/", name) + "/unit")
        elif op == "state":
            name = node.params["name"]
            if name not in state_ids:
                _fail(
                    "E-OVERLAY-001",
                    path + "/params/name",
                    f"a declared state id in {list(state_ids)}",
                    name,
                    remedy="Rate DAGs may reference only declared overlay parameters and state ids.",
                )
            result = variable_unit
        elif op in {"add", "sub", "neg"}:
            if not dependencies:
                _fail("E-UNIT-001", path, "at least one dependency", node.dependencies)
            result = dependencies[0]
            for dependency in dependencies[1:]:
                _require_same_unit(
                    dependency,
                    result,
                    path + "/unit",
                    f"matching units across {op}",
                    "an add/sub/neg node may not mix different unit scales",
                )
        elif op == "mul":
            result = _DIMENSIONLESS
            for dependency in dependencies:
                result = result * dependency
        elif op == "div":
            result = dependencies[0] / dependencies[1]
        elif op == "scale":
            result = dependencies[0]
        elif op == "pow":
            if len(dependencies) == 1:
                exponent = node.params.get("exponent")
                result = dependencies[0] ** Fraction(_require_number(exponent, path + "/params/exponent", "exponent"))
            else:
                exponent_node = node_map[node.dependencies[1]]
                value = exponent_node.params.get("value")
                exponent = Fraction(_require_number(value, path + "/params/exponent", "exponent"))
                result = dependencies[0] ** exponent
        elif op in {"exp", "log"}:
            if not _dimensionless(dependencies[0]):
                _fail("E-UNIT-002", path + "/unit", f"a dimensionless argument to {op}", dependencies[0].canonical)
            result = _DIMENSIONLESS
        elif op in {"hill_activate", "hill_repress"}:
            if not dependencies:
                _fail("E-UNIT-001", path, "exactly one regulator dependency", node.dependencies)
            regulator = dependencies[0]
            k_value = node.params.get("K")
            if isinstance(k_value, str):
                parameter = parameters.get(k_value)
                if parameter is None:
                    _fail(
                        "E-OVERLAY-001",
                        path + "/params/K",
                        "a declared overlay parameter id",
                        k_value,
                        remedy="Rate DAGs may reference only declared overlay parameters and state ids.",
                    )
                k_unit = _parse_unit(parameter.unit, _child("/parameters/", k_value) + "/unit")
                _require_same_unit(
                    k_unit,
                    regulator,
                    path + "/params/K",
                    f"a {k_value} unit matching the regulated pool unit",
                    "a Hill half-saturation constant cannot change the regulator unit",
                )
            else:
                _require_number(k_value, path + "/params/K", "Hill half-saturation constant", positive=True)
                if not _dimensionless(regulator):
                    _fail(
                        "E-UNIT-002",
                        path + "/params/K",
                        "a dimensioned K parameter for a dimensioned regulator",
                        "numeric K with a dimensioned regulator",
                    )
            n_value = node.params.get("n")
            if isinstance(n_value, str):
                parameter = parameters.get(n_value)
                if parameter is None:
                    _fail(
                        "E-OVERLAY-001",
                        path + "/params/n",
                        "a declared overlay parameter id",
                        n_value,
                        remedy="Rate DAGs may reference only declared overlay parameters and state ids.",
                    )
                if not _dimensionless(_parse_unit(parameter.unit, _child("/parameters/", n_value) + "/unit")):
                    _fail("E-UNIT-002", path + "/params/n", "a dimensionless Hill exponent", n_value)
            else:
                _require_number(n_value, path + "/params/n", "Hill exponent", positive=True)
            v_value = node.params.get("V")
            if isinstance(v_value, str):
                parameter = parameters.get(v_value)
                if parameter is None:
                    _fail(
                        "E-OVERLAY-001",
                        path + "/params/V",
                        "a declared overlay parameter id",
                        v_value,
                        remedy="Rate DAGs may reference only declared overlay parameters and state ids.",
                    )
                result = _parse_unit(parameter.unit, _child("/parameters/", v_value) + "/unit")
            else:
                _require_number(v_value, path + "/params/V", "Hill amplitude", positive=True)
                result = _DIMENSIONLESS
        elif op == "mass_action":
            rate_constant = node.params["rate_constant"]
            parameter = parameters.get(rate_constant)
            if parameter is None:
                _fail(
                    "E-OVERLAY-001",
                    path + "/params/rate_constant",
                    "a declared overlay parameter id",
                    rate_constant,
                    remedy="Rate DAGs may reference only declared overlay parameters and state ids.",
                )
            result = _parse_unit(parameter.unit, _child("/parameters/", rate_constant) + "/unit")
            reactants = node.params.get("reactants", {})
            if not isinstance(reactants, Mapping):
                _fail("E-OVERLAY-001", path + "/params/reactants", "a reactant mapping", type(reactants).__name__)
            for reactant, multiplicity in reactants.items():
                result = result * inferred[reactant] ** Fraction(int(multiplicity))
        else:  # pragma: no cover - RateDAG rejects unsupported ops first
            _fail("E-OVERLAY-001", path + "/op", "a supported operation", op)
        _require_same_unit(
            declared,
            result,
            path + "/unit",
            f"the inferred unit {result.canonical}",
            f"the declared annotation {declared.expression} must equal the inferred unit",
        )
        inferred[node_id] = result
        visiting.discard(node_id)
        return result

    for node in dag.nodes:
        resolve(node.id)
    expected = variable_unit / time_unit
    _require_same_unit(
        inferred[dag.output],
        expected,
        _child(base + "/nodes", dag.output) + "/unit",
        f"the declared reaction rate unit {expected.canonical}",
        "a reaction rate must be in variable_unit/time_unit",
    )
    return inferred


# ---------------------------------------------------------------------------
# Evidence validation


def _validate_references(parameter: OverlayParameter, index: int) -> None:
    base = f"/parameters/{index}"
    for position, reference in enumerate(parameter.references):
        path = f"{base}/references/{position}"
        record = _require_object(reference, path, _REFERENCE_FIELDS, (), "reference")
        pmid = record.get("pmid")
        doi = record.get("doi")
        if pmid is None and doi is None:
            _fail(
                "E-EVIDENCE-001",
                path,
                "a PMID or DOI locator for every literature reference",
                "neither PMID nor DOI",
            )
        if pmid is not None:
            _require_int(pmid, path + "/pmid", "PMID", positive=True)
        if doi is not None:
            _require_string(doi, path + "/doi", "DOI")
        for key in ("locator", "isoform", "species", "conditions"):
            if key not in record:
                _fail("E-EVIDENCE-001", path + "/" + key, f"a literature reference {key}", "missing")
            _require_string(record[key], path + "/" + key, f"reference {key}")
        metadata_only = record.get("metadata_only")
        if not isinstance(metadata_only, bool):
            _fail("E-EVIDENCE-001", path + "/metadata_only", "an explicit boolean metadata_only flag", metadata_only)
        if parameter.evidence_class == "declared_synthetic" and not metadata_only:
            _fail(
                "E-EVIDENCE-001",
                path + "/metadata_only",
                "a metadata-only citation for a declared-synthetic value",
                False,
                remedy="A declared-synthetic value may cite regulation metadata but must never claim a measured value.",
            )
        for key in ("title", "journal", "note"):
            if key in record:
                text = _require_string(record[key], path + "/" + key, f"reference {key}", allow_empty=True)
                if len(text) > 400:
                    _fail(
                        "E-EVIDENCE-001",
                        path + "/" + key,
                        "short citation metadata (<= 400 characters)",
                        f"{len(text)} characters",
                        remedy="Overlays distribute citation metadata only; article text is never copied.",
                    )
        if "year" in record:
            _require_int(record["year"], path + "/year", "publication year", positive=True)
    if parameter.evidence_class != "declared_synthetic":
        if not parameter.references:
            _fail("E-EVIDENCE-001", f"{base}/references", "at least one locatable reference", "missing")
        if all(bool(reference.get("metadata_only", False)) for reference in parameter.references):
            _fail(
                "E-EVIDENCE-001",
                f"{base}/references",
                "at least one non-metadata kinetic-evidence reference",
                "metadata-only citations",
            )


def _validate_conditions(parameter: OverlayParameter, index: int) -> None:
    path = f"/parameters/{index}/conditions"
    record = _require_object(parameter.conditions, path, _CONDITION_FIELDS, (), "conditions")
    status = record.get("condition_status")
    if status is None:
        _fail("E-EVIDENCE-001", path + "/condition_status", "an explicit condition status", "missing")
    _require_string(status, path + "/condition_status", "condition status")
    if status not in CONDITION_STATUSES:
        _fail("E-EVIDENCE-001", path + "/condition_status", f"one of {sorted(CONDITION_STATUSES)}", status)
    if parameter.evidence_class == "declared_synthetic":
        if status != "synthetic_demo_no_assay_conditions":
            _fail(
                "E-EVIDENCE-001",
                path + "/condition_status",
                "synthetic_demo_no_assay_conditions for a declared-synthetic value",
                status,
            )
    elif status == "synthetic_demo_no_assay_conditions":
        _fail(
            "E-EVIDENCE-001",
            path + "/condition_status",
            "measured/partially_measured/not_extracted for a literature-backed value",
            status,
        )
    for key in ("system", "temperature", "ph", "assay_buffer"):
        if key in record:
            _require_string(record[key], path + "/" + key, f"condition {key}", allow_empty=True)


def _validate_parameter_evidence(parameter: OverlayParameter, index: int) -> None:
    base = f"/parameters/{index}"
    _require_id(parameter.evidence_class, base + "/evidence_class", "evidence class")
    if parameter.evidence_class not in EVIDENCE_CLASSES:
        _fail("E-EVIDENCE-001", base + "/evidence_class", f"one of {sorted(EVIDENCE_CLASSES)}", parameter.evidence_class)
    if parameter.review_status not in REVIEW_STATUSES:
        _fail("E-EVIDENCE-001", base + "/review_status", f"one of {sorted(REVIEW_STATUSES)}", parameter.review_status)
    _validate_references(parameter, index)
    _validate_conditions(parameter, index)
    if parameter.evidence_class == "declared_synthetic":
        lowered = parameter.notes.lower()
        if "synthetic" not in lowered or "not measured" not in lowered:
            _fail(
                "E-EVIDENCE-001",
                base + "/notes",
                "an explicit declared-synthetic disclaimer containing 'synthetic' and 'not measured'",
                parameter.notes,
                remedy="Declared-synthetic parameters must not masquerade as measured values.",
            )


def _validate_parameter_units(
    parameter: OverlayParameter, index: int, variable_unit: Unit, time_unit: Unit
) -> None:
    path = f"/parameters/{index}/unit"
    unit = _parse_unit(parameter.unit, path)
    role = parameter.role
    if role == "rate_constant":
        dimensions = _dimension_map(unit)
        extra = sorted(set(dimensions) - {"amount", "length", "time"})
        if extra or dimensions.get("time") != Fraction(-1):
            _fail(
                "E-UNIT-002",
                path,
                "a rate constant with exactly one inverse time dimension (e.g. 1/s or 1/(mM*s))",
                unit.canonical,
            )
        amount = dimensions.get("amount", Fraction(0))
        length = dimensions.get("length", Fraction(0))
        if amount not in {Fraction(0), Fraction(-1)} or length != -3 * amount:
            _fail(
                "E-UNIT-002",
                path,
                "a first-order (1/s) or second-order (1/(variable_unit*s)) rate constant",
                unit.canonical,
            )
    elif role in {"km", "buffer"}:
        if not _same_unit(unit, variable_unit):
            _fail(
                "E-UNIT-002",
                path,
                f"the declared variable unit {variable_unit.expression!r} (same scale, no implicit conversion)",
                unit.canonical,
                remedy="Declare the parameter in the overlay variable unit; implicit conversions are rejected.",
            )
    elif role == "hill_exponent":
        if not _dimensionless(unit):
            _fail(
                "E-UNIT-002",
                path,
                "a dimensionless Hill exponent",
                unit.canonical,
            )


# ---------------------------------------------------------------------------
# Overlay validation


def _validate_states(overlay: StageHKineticOverlay) -> None:
    if tuple(overlay.state_ids) != STAGE_H_STATE_IDS:
        _fail(
            "E-OVERLAY-001",
            "/state_ids",
            f"the fixed slice state order {list(STAGE_H_STATE_IDS)}",
            list(overlay.state_ids),
        )


def _validate_provenance(overlay: StageHKineticOverlay) -> None:
    path = "/provenance"
    provenance = overlay.provenance
    _require_object(
        provenance, path, _PROVENANCE_FIELDS, tuple(sorted(_PROVENANCE_FIELDS)), "overlay provenance"
    )
    _require_string(provenance["author"], path + "/author", "author")
    _require_string(provenance["created_at"], path + "/created_at", "creation date")
    declared = _require_bool(provenance["declared_synthetic"], path + "/declared_synthetic", "declared-synthetic flag")
    statement = _require_string(
        provenance["declared_synthetic_statement"], path + "/declared_synthetic_statement", "declaration statement"
    )
    _require_string(provenance["fixture"], path + "/fixture", "fixture path")
    if provenance["review_status"] not in REVIEW_STATUSES:
        _fail(
            "E-EVIDENCE-001",
            path + "/review_status",
            f"one of {sorted(REVIEW_STATUSES)}",
            provenance["review_status"],
        )
    licensing = _require_object(
        provenance["licensing"], path + "/licensing", _LICENSING_FIELDS, tuple(sorted(_LICENSING_FIELDS)), "licensing"
    )
    if _require_bool(
        licensing["article_text_redistributed"], path + "/licensing/article_text_redistributed", "license flag"
    ):
        _fail(
            "E-EVIDENCE-001",
            path + "/licensing/article_text_redistributed",
            "no redistributed article text",
            True,
        )
    _require_string(licensing["parameters_redistributed"], path + "/licensing/parameters_redistributed", "license statement")
    _require_string(licensing["statement"], path + "/licensing/statement", "license statement")
    pmids_payload = _require_array(provenance["literature_pmids"], path + "/literature_pmids", "PMIDs", non_empty=True)
    pmids = tuple(
        _require_int(item, _child(path + "/literature_pmids", position), "PMID", positive=True)
        for position, item in enumerate(pmids_payload)
    )
    digests = _require_object(
        provenance["source_digests"],
        path + "/source_digests",
        _SOURCE_DIGEST_KEYS,
        tuple(sorted(_SOURCE_DIGEST_KEYS)),
        "source digests",
    )
    for key in sorted(_SOURCE_DIGEST_KEYS):
        digest = _require_string(digests[key], _child(path + "/source_digests", key), "SHA-256 digest")
        if not _HEX64.match(digest):
            _fail("E-OVERLAY-001", _child(path + "/source_digests", key), "a lowercase SHA-256 hex digest", digest)

    synthetic_parameters = [item for item in overlay.parameters if item.evidence_class == "declared_synthetic"]
    if synthetic_parameters and not declared:
        _fail(
            "E-EVIDENCE-001",
            path + "/declared_synthetic",
            "true when the overlay contains declared-synthetic parameters",
            False,
            remedy="Declared-synthetic values must be flagged in the overlay provenance.",
        )
    if not synthetic_parameters and declared:
        _fail(
            "E-EVIDENCE-001",
            path + "/declared_synthetic",
            "false when no parameter is declared synthetic",
            True,
        )
    if synthetic_parameters:
        lowered = statement.lower()
        if "synthetic" not in lowered or "not measured" not in lowered:
            _fail(
                "E-EVIDENCE-001",
                path + "/declared_synthetic_statement",
                "a statement containing 'synthetic' and 'not measured'",
                statement,
            )
        joint_assumptions = " ".join(overlay.assumptions).lower()
        if "synthetic" not in joint_assumptions or "not measured" not in joint_assumptions:
            _fail(
                "E-EVIDENCE-001",
                "/assumptions",
                "an assumption flagging the declared-synthetic values as not measured",
                "missing declaration assumption",
            )
    referenced_pmids = {
        int(reference["pmid"])
        for parameter in overlay.parameters
        for reference in parameter.references
        if reference.get("pmid") is not None
    }
    required = set(STAGE_H_LITERATURE_PMIDS)
    if not required.issubset(set(pmids)):
        _fail(
            "E-EVIDENCE-001",
            path + "/literature_pmids",
            f"the H-2 regulation-evidence PMIDs {sorted(required)}",
            sorted(set(pmids)),
        )
    missing_citations = required - referenced_pmids
    if missing_citations:
        _fail(
            "E-EVIDENCE-001",
            "/parameters",
            f"parameter references citing the H-2 regulation metadata PMIDs {sorted(missing_citations)}",
            sorted(referenced_pmids),
        )


def _validate_buffer_parameters(overlay: StageHKineticOverlay) -> Mapping[str, OverlayParameter]:
    parameters = {item.id: item for item in overlay.parameters}
    buffers = [item for item in overlay.parameters if item.role == "buffer"]
    buffer_ids = [item.id for item in buffers]
    if set(buffer_ids) != set(BUFFER_PARAMETER_IDS):
        _fail(
            "E-OVERLAY-001",
            "/parameters",
            f"the fixed buffered-pool parameters {list(BUFFER_PARAMETER_IDS)}",
            sorted(buffer_ids),
        )
    for item in buffers:
        if item.target_reaction != "shared":
            _fail(
                "E-OVERLAY-001",
                _child("/parameters", item.id) + "/target_reaction",
                "'shared' for a buffered pool parameter",
                item.target_reaction,
            )
    return parameters


def _validate_parameter_targets(
    overlay: StageHKineticOverlay, parameters: Mapping[str, OverlayParameter]
) -> None:
    reaction_ids = {item.reaction_id for item in overlay.reactions}
    referenced: dict[str, set[str]] = {reaction_id: set() for reaction_id in reaction_ids}
    for index, reaction in enumerate(overlay.reactions):
        for name in reaction.referenced_parameter_ids:
            referenced[reaction.reaction_id].add(name)
    for index, parameter in enumerate(overlay.parameters):
        path = f"/parameters/{index}"
        target = parameter.target_reaction
        if target != "shared" and target not in reaction_ids:
            _fail(
                "E-OVERLAY-001",
                path + "/target_reaction",
                "a covered reaction id or 'shared'",
                target,
            )
        if target == "shared":
            continue
        if parameter.id not in referenced.get(target, set()):
            _fail(
                "E-OVERLAY-001",
                path + "/id",
                f"the parameter to be referenced by its target reaction {target}",
                "unreferenced parameter",
                remedy="Every reaction-owned parameter must be consumed by exactly its declared rate DAG.",
            )
    for reaction_id, names in referenced.items():
        for name in sorted(names):
            parameter = parameters.get(name)
            if parameter is None:  # pragma: no cover - reported by DAG inference first
                _fail("E-OVERLAY-001", f"/reactions/{reaction_id}", "a declared overlay parameter id", name)
            if parameter.target_reaction not in {reaction_id, "shared"}:
                _fail(
                    "E-OVERLAY-001",
                    f"/reactions/{reaction_id}/parameter_ids",
                    f"a parameter owned by {reaction_id} or 'shared'",
                    f"{name} owned by {parameter.target_reaction}",
                )


def _validate_reaction_coverage(
    overlay: StageHKineticOverlay, expected_reactions: tuple[ExpectedReaction, ...]
) -> None:
    if not expected_reactions:
        _fail("E-OVERLAY-001", "/reactions", "a non-empty expected executable reaction set", expected_reactions)
    expected = {item.reaction_id: item for item in expected_reactions}
    if len(expected) != len(expected_reactions):
        _fail("E-OVERLAY-001", "/reactions", "unique expected reaction ids", sorted(expected))
    expected_releases = {item.release for item in expected_reactions}
    if expected_releases != {overlay.source_release}:
        _fail(
            "E-OVERLAY-001",
            "/source_release",
            f"the structural fixture release {sorted(expected_releases)}",
            overlay.source_release,
        )
    seen: set[str] = set()
    for index, reaction in enumerate(overlay.reactions):
        path = f"/reactions/{index}"
        expected_reaction = expected.get(reaction.reaction_id)
        if expected_reaction is None:
            _fail(
                "E-OVERLAY-001",
                path + "/reaction_id",
                f"one of the expected executable reactions {sorted(expected)}",
                reaction.reaction_id,
                remedy="An overlay may not invent an executable reaction outside the declared coverage.",
            )
        if reaction.reaction_id in seen:
            _fail(
                "E-OVERLAY-001",
                path + "/reaction_id",
                "exactly one kinetics record per executable reaction",
                reaction.reaction_id,
            )
        seen.add(reaction.reaction_id)
        if reaction.source != expected_reaction.source:
            _fail("E-OVERLAY-001", path + "/source", expected_reaction.source, reaction.source)
        if reaction.source_version != expected_reaction.source_version:
            _fail(
                "E-OVERLAY-001",
                path + "/source_version",
                expected_reaction.source_version,
                reaction.source_version,
            )
        if reaction.rhea_id != expected_reaction.rhea_id:
            _fail("E-OVERLAY-001", path + "/rhea_id", expected_reaction.rhea_id, reaction.rhea_id)
        if reaction.direction != expected_reaction.direction:
            _fail(
                "E-DIRECTION-001",
                path + "/direction",
                expected_reaction.direction,
                reaction.direction,
                remedy="The executable direction must match the reviewed structural direction; no direction is guessed.",
            )
    missing = sorted(set(expected) - seen)
    if missing:
        _fail(
            "E-OVERLAY-001",
            "/reactions",
            f"exactly one kinetics record for every executable reaction; missing {missing}",
            sorted(seen),
            remedy="An uncovered executable reaction blocks executable module assembly.",
        )


def _validate_rate_dags(
    overlay: StageHKineticOverlay,
    parameters: Mapping[str, OverlayParameter],
    variable_unit: Unit,
    time_unit: Unit,
) -> None:
    state_ids = tuple(overlay.state_ids)
    for index, reaction in enumerate(overlay.reactions):
        base = f"/reactions/{index}"
        for node in reaction.rate_dag.nodes:
            if node.op in {"input", "context", "time"}:
                _fail(
                    "E-OVERLAY-001",
                    _child(base + "/rate_dag/nodes", node.id) + "/op",
                    "a parameter or state leaf for the kinetic overlay",
                    node.op,
                    remedy="Overlay rate DAGs may reference only declared parameters and state ids.",
                )
        referenced = reaction.referenced_parameter_ids
        declared_ids = tuple(sorted(reaction.parameter_ids))
        if referenced != declared_ids:
            _fail(
                "E-OVERLAY-001",
                base + "/parameter_ids",
                f"exactly the referenced parameters {list(referenced)}",
                list(declared_ids),
                remedy="The parameter id list must match the rate DAG references exactly.",
            )
        _infer_dag_units(
            reaction,
            index,
            parameters,
            state_ids,
            variable_unit,
            time_unit,
        )


def validate_overlay(
    overlay: StageHKineticOverlay,
    expected_reactions: Iterable[ExpectedReaction] | None = None,
) -> StageHKineticOverlay:
    """Validate one constructed overlay against the full H-3a contract.

    Returns the same overlay so callers can use it as an expression; a violation
    raises :class:`cytoweave.errors.ContractError` with a root-relative JSON
    Pointer diagnostic path.
    """

    if not isinstance(overlay, StageHKineticOverlay):
        _fail("E-OVERLAY-001", "", "a StageHKineticOverlay", type(overlay).__name__)
    expected = tuple(STAGE_H_EXECUTABLE_REACTIONS if expected_reactions is None else expected_reactions)
    variable_unit = _parse_unit(overlay.variable_unit, "/variable_unit")
    if not _same_dimensions(variable_unit, Unit(_CONDITIONS_CONCENTRATION)):
        _fail(
            "E-UNIT-002",
            "/variable_unit",
            "a concentration variable unit (e.g. mM)",
            variable_unit.canonical,
        )
    time_unit = _parse_unit(overlay.time_unit, "/time_unit")
    if not _same_dimensions(time_unit, Unit(_CONDITIONS_TIME)):
        _fail("E-UNIT-002", "/time_unit", "a time unit (e.g. s)", time_unit.canonical)
    _validate_states(overlay)
    for index, parameter in enumerate(overlay.parameters):
        _validate_parameter_evidence(parameter, index)
        _validate_parameter_units(parameter, index, variable_unit, time_unit)
    parameters = _validate_buffer_parameters(overlay)
    _validate_reaction_coverage(overlay, expected)
    _validate_rate_dags(overlay, parameters, variable_unit, time_unit)
    _validate_parameter_targets(overlay, parameters)
    _validate_provenance(overlay)
    return overlay


# ---------------------------------------------------------------------------
# Public loader


def load_overlay(
    path: str | Path,
    *,
    expected_digest: str | None = None,
    expected_reactions: Iterable[ExpectedReaction] | None = None,
) -> StageHKineticOverlay:
    """Load one overlay JSON document through the strict Stage H-3a contract.

    ``expected_digest`` pins the *content* digest of the decoded overlay (the
    same value as ``StageHKineticOverlay.digest`` and
    :data:`FIXTURE_OVERLAY_DIGEST`), not the raw file SHA-256.  No network,
    import, URI, shell or expression evaluation is ever performed.
    """

    source = Path(path)
    try:
        raw = source.read_bytes()
    except OSError as exc:
        _fail("E-OVERLAY-001", "/", "a readable overlay JSON file", type(exc).__name__, remedy=str(exc))
    if raw.startswith(b"\xef\xbb\xbf"):
        _fail(
            "E-OVERLAY-001",
            "/",
            "UTF-8 JSON without a byte-order mark",
            "UTF-8 BOM",
            remedy="The loader does not silently strip a BOM.",
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        _fail("E-OVERLAY-001", "/", "UTF-8 encoded JSON text", type(exc).__name__, remedy=str(exc))
    payload = _strict_loads(text)
    overlay = _read_overlay(payload)
    validate_overlay(overlay, expected_reactions=expected_reactions)
    if expected_digest is not None:
        if not isinstance(expected_digest, str) or not _HEX64.match(expected_digest):
            _fail("E-OVERLAY-001", "/digest", "a lowercase SHA-256 hex digest", expected_digest)
        actual = overlay.digest
        if actual != expected_digest:
            _fail(
                "E-OVERLAY-001",
                "/digest",
                expected_digest,
                actual,
                remedy="An overlay change must change its content digest; re-pin the expected digest explicitly.",
            )
    return overlay


# ---------------------------------------------------------------------------
# Registry


class OverlayRegistry:
    """Exact unique overlay resolution keyed by reaction identity tuple.

    The key is ``(source, release, reaction_id, direction)``.  Two records for
    the same key are an explicit ambiguity error; a missing key is never
    resolved by name similarity or by a different direction.
    """

    __slots__ = ("_entries", "_overlays")

    def __init__(self, overlays: Iterable[StageHKineticOverlay] = ()) -> None:
        self._entries: dict[OverlayKey, ReactionKinetics] = {}
        self._overlays: dict[str, StageHKineticOverlay] = {}
        for overlay in overlays:
            self.register(overlay)

    def register(self, overlay: StageHKineticOverlay) -> None:
        if not isinstance(overlay, StageHKineticOverlay):
            _fail("E-OVERLAY-001", "/registry", "a StageHKineticOverlay", type(overlay).__name__)
        validate_overlay(overlay)
        if overlay.overlay_id in self._overlays:
            _fail(
                "E-OVERLAY-001",
                "/registry",
                "one overlay per overlay id",
                overlay.overlay_id,
                remedy="Duplicate overlay ids make provenance ambiguous.",
            )
        for reaction in overlay.reactions:
            key = OverlayKey(
                source=reaction.source,
                release=overlay.source_release,
                reaction_id=reaction.reaction_id,
                direction=reaction.direction,
            )
            existing = self._entries.get(key)
            if existing is not None:
                _fail(
                    "E-OVERLAY-001",
                    "/registry",
                    "exactly one kinetic overlay per (source, release, reaction_id, direction)",
                    {"key": (key.source, key.release, key.reaction_id, key.direction), "reaction": key.reaction_id},
                    remedy="Multiple candidate overlays for one reaction identity are an explicit ambiguity error.",
                )
            self._entries[key] = reaction
        self._overlays[overlay.overlay_id] = overlay

    def resolve(
        self,
        source: str,
        release: str,
        reaction_id: str,
        direction: str | None = None,
    ) -> ReactionKinetics:
        requested = DIRECTION_FORWARD if direction is None else direction
        key = OverlayKey(source=source, release=release, reaction_id=reaction_id, direction=requested)
        reaction = self._entries.get(key)
        if reaction is not None:
            return reaction
        near_misses = sorted(
            entry.direction
            for entry in self._entries
            if (entry.source, entry.release, entry.reaction_id) == (source, release, reaction_id)
        )
        if near_misses:
            _fail(
                "E-DIRECTION-001",
                "/registry",
                requested,
                near_misses,
                remedy="A reaction resolved only under a different direction is not silently reused.",
            )
        _fail(
            "E-OVERLAY-001",
            "/registry",
            "a covered (source, release, reaction_id, direction)",
            {"source": source, "release": release, "reaction_id": reaction_id, "direction": requested},
        )

    def resolve_key(self, key: OverlayKey) -> ReactionKinetics:
        return self.resolve(key.source, key.release, key.reaction_id, key.direction)

    @property
    def keys(self) -> tuple[OverlayKey, ...]:
        return tuple(sorted(self._entries, key=lambda item: (item.source, item.release, item.reaction_id, item.direction)))

    @property
    def overlays(self) -> tuple[StageHKineticOverlay, ...]:
        return tuple(self._overlays[key] for key in sorted(self._overlays))

    @property
    def kinetics(self) -> tuple[ReactionKinetics, ...]:
        return tuple(self._entries[key] for key in self.keys)

    @property
    def digest(self) -> str:
        return _sha256(_canonical_json([overlay.digest for overlay in self.overlays]))


#: Content digest of the committed fixture overlay
#: (``tests/fixtures/stage_h_human_glycolysis/kinetic_overlay.json``).  This is
#: a convenience pin for fixtures/tests, not a trust anchor: callers that need
#: to pin bytes must pass ``expected_digest`` explicitly.  Changing the
#: committed fixture changes this constant; that change must be reviewed
#: together with any downstream H-3b consumer.
FIXTURE_OVERLAY_DIGEST = "8260997b134dc086aa9b110c25d9639eb097247ec80f0121c9f867acc759ff7b"
