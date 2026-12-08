"""Semantic identity projection for validated Cytoweave declarations.

Identity here means **equivalence under one explicit, versioned projection**,
not a replacement for the raw evidence digests.  ``model_digest`` and
``problem_digest`` stay byte-for-byte spelling-sensitive (INV-37/38); this
module only adds a second, opt-in identity, as approved by the 2026-12
development plan (dual identity, human decision 1).

What the ``semantic-v1`` profile projects (INV-41/51, FN-87/88, DIFF-13/16):

* the fixed profile name and version are part of the hashed structure
  (``{"profile": ..., "kind": ..., "payload": ...}``), so two profiles can
  never collide;
* only *validated* declarations are projected: ``ModelSpec`` through
  ``specs.validate_model`` and ``ProblemSpec`` through
  ``specs.validate_problem``.  Invalid input is rejected with
  ``ContractError(report)`` and never projected;
* unit-bearing parameter bindings are converted to the declared parameter
  unit with ``specs.binding_value_in_declared_unit``; the supplied unit
  spelling is projected away, but the *declared* unit remains in the model
  payload, so a declared-unit change with unchanged numeric values stays
  distinct;
* unit strings on declared fields (variable/parameter units, observed unit,
  approximation-unit maps, event directive units) are projected to their
  ``units.Unit`` representation (dimension powers plus a positive scale), so
  spelling aliases such as ``"1/s"`` and ``"s^-1"`` collapse;
* numeric leaves are normalised for integer/float spelling and ``-0.0`` only
  (``1`` and ``1.0`` are the same number).  There is no tolerance and no
  rounding; non-finite values and integers outside the JSON-safe range are
  rejected instead of being projected;
* semantically set-like collections enumerated by INV-51/INV-41 -- ``entities``,
  ``parameters``, ``channels``, ``observations``, ``interventions``,
  ``constraints`` and ``approximations`` -- are sorted by declared ``id`` only
  when every element carries a unique stable id.  Duplicate approximation ids
  are rejected (``E-SCHEMA-001``);
* every other array keeps declaration order: ``state_order``,
  ``channel_order``, ``scheduled_events`` (and event time/order), ``output_grid``,
  RateDAG node order/dependencies, ``variables``/``blocks`` order, and metadata
  or provenance sequences.  Metadata and provenance values are included
  deterministically rather than dropped.

Confirmed ``semantic-v1`` boundaries (frozen; these are documented, not bugs to
"fix" inside v1):

* scheduled-event directives are **not** unit-normalised before projection.
  ``InterventionDirective.value`` and ``InterventionDirective.unit`` are hashed
  as declared (the unit as its own ``units.Unit`` expression, never converted to
  the resolved target variable's declared unit).  Runtime execution does convert
  an event quantity to the target's declared unit
  (``backends._apply_events`` calls ``binding_value_in_declared_unit``), so two
  execution-equivalent events -- for example ``value=60, unit="s"`` and
  ``value=1, unit="min"`` written against a variable declared in ``s`` -- keep
  different ``semantic-v1`` digests.  Equal digests therefore do not prove run
  equivalence, and unequal digests do not prove different execution; changing
  this behaviour is a new profile, never a silent v1 patch.
* ``RateNode.unit`` annotations and any unit-like strings inside RateDAG or
  declaration metadata/provenance are opaque declared data, not interpreted unit
  expressions: they are preserved verbatim (NFC only).  ``unit="1/s"`` versus
  ``unit="s^-1"`` on a rate node, or the same spelling change inside metadata,
  keeps distinct identities.  Only the explicit ``_UNIT_FIELDS`` entries
  (declared variable/parameter units, observation ``observed_unit``, event
  directive ``unit``, approximation ``units``) are parsed and projected to
  canonical dimension/scale form, where same-scale spelling aliases collapse.
* a declared unit-scale change with an unchanged numeric binding stays distinct.
  Parameter bindings are projected in the *declared* unit and the declared unit
  is itself part of the payload, so ``ParameterSpec(unit="1/s")`` and
  ``ParameterSpec(unit="1/min")`` bound to the same raw numeric value are
  different declarations (1/s versus 1/min) and hash differently.  Aliases of
  one unit collapse; different declared scales do not.

What this identity deliberately does **not** claim:

* **No cross-profile equivalence.**  Only ``semantic-v1`` is defined; the
  digest of one profile may not be compared with another, and an unknown
  profile is rejected rather than silently reusing ``semantic-v1``.
* **No cache or runtime equivalence.**  This digest is not a compiled-problem
  recipe, cache key, simulation key or evidence digest.  Backend, solver,
  precision, tolerance, event plan, output selection and RNG metadata are not
  covered here (FN-78/79, INV-32/34); equal semantic digests need not produce
  the same columns, ordering or results.
* **No floating-path approximation.**  There is no numerical tolerance,
  rounding or "physically close" merging: two floating-point routes that
  differ in the last bit remain distinct, and a declaration that merely looks
  physically equivalent is not merged unless this exact projection says so.
* **No silent unit rewriting.**  Only parameter bindings are unit-normalised.
  Scheduled-event directive values keep their declared numeric spelling and are
  not converted to the target's declared unit; ``RateNode.unit`` annotations
  (rates only registers those strings, ``DIFF-03``), opaque ``Any`` payloads and
  metadata keep their declared representation, and unit-like strings inside them
  do not collapse.  A structure directive's ``unit`` is not part of model
  validation, so an unparseable one is rejected here with ``E-UNIT-001``.
* **No total coverage.**  Only the representable, validated subset is
  projected; unsupported values raise ``E-SERIAL-001``.

Raw provenance and expression evidence remain in the original artifacts; the
raw digests are unchanged by this module (INV-37/38, FN-83).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from fractions import Fraction
import math
import numbers
import unicodedata
from typing import Any

from ._jsonptr import child_pointer
from .errors import ContractError, contract_error
from .specs import (
    ApproximationRecord,
    InterventionDirective,
    InterventionSpec,
    ModelSpec,
    ObservationKernel,
    ObservationSpec,
    ParameterSpec,
    ProblemSpec,
    VariableSpec,
    binding_value_in_declared_unit,
    stable_digest,
    validate_model,
    validate_problem,
)
from .units import Unit, UnitParseError, parse_unit


PROFILE = "semantic-v1"
SUPPORTED_PROFILES: tuple[str, ...] = (PROFILE,)

_MAX_SAFE_INTEGER = 2**53 - 1

# Unit strings are projected only on fields whose contract defines them as
# explicit unit expressions.  Everything else (operator annotations, opaque
# payloads, metadata) is preserved as declared.
_UNIT_FIELDS: dict[type, frozenset[str]] = {
    VariableSpec: frozenset({"unit"}),
    ParameterSpec: frozenset({"unit"}),
    ObservationKernel: frozenset({"observed_unit"}),
    InterventionDirective: frozenset({"unit"}),
}

# INV-51 / INV-41 set-like fields: order is not semantic *only* when every
# element has a unique stable id.  ``state_order``, ``channel_order``,
# ``scheduled_events``, ``output_grid``, DAG node order and metadata arrays are
# intentionally absent.
_SORTED_COLLECTIONS: dict[type, frozenset[str]] = {
    ModelSpec: frozenset(
        {"entities", "parameters", "channels", "observations", "interventions", "constraints"}
    ),
    ProblemSpec: frozenset({"approximations"}),
}


def semantic_form(spec: ModelSpec | ProblemSpec, profile: str = PROFILE) -> dict[str, Any]:
    """Return the canonical structure hashed by :func:`semantic_digest`.

    The returned mapping is deterministic plain data and already contains the
    profile and kind wrapper.  It exists so callers can inspect or persist the
    exact identity input without re-deriving the projection.
    """

    if not isinstance(profile, str) or not profile or not unicodedata.is_normalized("NFC", profile):
        raise contract_error(
            "E-SCHEMA-001", "/profile", "a non-empty NFC semantic profile name", profile,
            remedy="Name the registered semantic identity profile explicitly.",
        )
    if profile not in SUPPORTED_PROFILES:
        raise contract_error(
            "E-SCHEMA-001", "/profile", f"one of {list(SUPPORTED_PROFILES)}", profile,
            remedy=(
                "Only the semantic-v1 projection is defined.  Register a new projection "
                "before claiming a different profile; profiles are not interchangeable."
            ),
        )

    if isinstance(spec, ModelSpec):
        report = validate_model(spec)
        kind = "ModelSpec"
    elif isinstance(spec, ProblemSpec):
        report = validate_problem(spec)
        kind = "ProblemSpec"
    else:
        raise contract_error(
            "E-SCHEMA-001", "", "a ModelSpec or ProblemSpec", type(spec).__name__,
            remedy="Only validated declarations have a semantic identity.",
        )

    if not report.ok:
        raise ContractError(report)

    return {"profile": profile, "kind": kind, "payload": _project_value(spec, "")}


def semantic_digest(spec: ModelSpec | ProblemSpec, profile: str = PROFILE) -> str:
    """Return lowercase SHA-256 hex of the ``semantic-v1`` projected form.

    The spec is validated first; invalid specs raise ``ContractError`` carrying
    the ``ValidationReport``.  The raw ``model_digest``/``problem_digest`` are
    never consulted or modified.
    """

    return stable_digest(semantic_form(spec, profile))


# ---------------------------------------------------------------------------
# Projection helpers


def _fraction_text(value: Fraction) -> str:
    fraction = Fraction(value)
    if fraction.denominator == 1:
        return str(fraction.numerator)
    return f"{fraction.numerator}/{fraction.denominator}"


def _normalized_number(value: Any, path: str) -> float:
    if isinstance(value, numbers.Integral):
        integer = int(value)
        if abs(integer) > _MAX_SAFE_INTEGER:
            raise contract_error(
                "E-SERIAL-001", path, "an integer within the JSON-safe range", integer,
                remedy="Use an explicit external digest array instead of an unsafe integer.",
            )
        # Exact: every safe integer is exactly representable as a binary64.
        return float(integer)
    number = float(value)
    if not math.isfinite(number):
        raise contract_error(
            "E-SERIAL-001", path, "a finite numeric value", repr(value),
            remedy="Non-finite declarations are rejected, not projected.",
        )
    # ``-0.0 == 0.0``; only the signed-zero spelling is normalised here.
    return 0.0 if number == 0.0 else number


def _project_unit(expression: Any, path: str) -> dict[str, Any]:
    """Project one unit expression to rational dimensions plus a positive scale."""

    try:
        unit = parse_unit(expression)
    except (UnitParseError, TypeError, ValueError):
        raise contract_error(
            "E-UNIT-001", path, "a parseable explicit unit expression", expression,
            remedy="Semantic identity requires representable declared units.",
        ) from None
    scale = float(unit.scale)
    if not math.isfinite(scale) or scale <= 0:
        raise contract_error("E-UNIT-001", path, "a finite positive unit scale", scale)
    return {
        "dimensions": [[name, _fraction_text(power)] for name, power in unit.dimensions],
        "scale": scale,
    }


def _project_value(value: Any, path: str) -> Any:
    """Project one declaration value into deterministic plain JSON data."""

    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Enum):
        return _project_value(value.value, path)
    if isinstance(value, str):
        if not unicodedata.is_normalized("NFC", value):
            raise contract_error("E-SERIAL-001", path, "NFC strings", "non-NFC string")
        return value
    if isinstance(value, numbers.Integral):
        return _normalized_number(value, path)
    if isinstance(value, numbers.Real):
        return _normalized_number(value, path)
    if isinstance(value, Unit):
        return _project_unit(value, path)
    # Pure-data operators own their stable public codec; never traverse their
    # derived node index (FN-83).  RateDAG node order and dependencies are
    # preserved by ``to_dict``.
    if type(value).__name__ == "RateDAG" and callable(getattr(value, "to_dict", None)):
        return _project_value(value.to_dict(), path)
    if is_dataclass(value) and not isinstance(value, type):
        return _project_dataclass(value, path)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise contract_error("E-SERIAL-001", path, "string mapping keys", repr(key))
            if not unicodedata.is_normalized("NFC", key):
                raise contract_error("E-SERIAL-001", path, "NFC mapping keys", key)
            result[key] = _project_value(item, child_pointer(path, key))
        return result
    if isinstance(value, (tuple, list)):
        return [_project_value(item, f"{path}/{index}") for index, item in enumerate(value)]
    raise contract_error(
        "E-SERIAL-001", path, "a declaration composed of supported JSON values",
        type(value).__name__,
        remedy="Register/serialize operator objects before projecting them.",
    )


def _stable_id(item: Any) -> str | None:
    """Return the declared stable id of one collection element, if it has one."""

    if isinstance(item, ObservationKernel):
        return item.id
    if isinstance(item, ObservationSpec):
        return item.observation_id
    if isinstance(item, InterventionSpec):
        return item.intervention_id
    identifier = getattr(item, "id", None)
    return identifier if isinstance(identifier, str) and identifier else None


def _ordered_collection(items: Any, path: str, *, require_unique: bool) -> list[Any]:
    """Sort a set-like collection by id only when every id is unique."""

    ordered = list(items)
    identifiers = [_stable_id(item) for item in ordered]
    if all(identifier is not None for identifier in identifiers):
        if len(set(identifiers)) == len(identifiers):
            return [item for _, item in sorted(zip(identifiers, ordered), key=lambda pair: pair[0])]
        if require_unique:
            seen: set[str] = set()
            duplicates: set[str] = set()
            for identifier in identifiers:
                if identifier in seen:
                    duplicates.add(identifier)  # type: ignore[arg-type]
                seen.add(identifier)  # type: ignore[arg-type]
            raise contract_error(
                "E-SCHEMA-001", path, "unique approximation record IDs", sorted(duplicates),
                stage="problem",
                remedy="Duplicate approximation IDs cannot be projected to one semantic identity.",
            )
    # No unique stable id: declaration order is the only unambiguous form.
    return ordered


def _project_binding(parameter: ParameterSpec, binding: Any, path: str) -> dict[str, Any]:
    """Project one parameter binding to its declared-unit numeric value."""

    converted = binding_value_in_declared_unit(parameter, binding)
    projected: dict[str, Any] = {"value": _project_value(converted, child_pointer(path, "value"))}
    if isinstance(binding, Mapping) and "value" in binding:
        for key, item in binding.items():
            if key in {"value", "unit"}:
                # ``value`` is projected above; ``unit`` becomes the declared unit.
                continue
            if not isinstance(key, str):
                raise contract_error("E-SERIAL-001", path, "string binding keys", repr(key))
            projected[key] = _project_value(item, child_pointer(path, key))
    return projected


def _project_bindings(problem: ProblemSpec, bindings: Any, path: str) -> dict[str, Any]:
    parameters = {
        item.id: item for item in problem.model.parameters if isinstance(item, ParameterSpec)
    }
    result: dict[str, Any] = {}
    for name, binding in bindings.items():
        parameter = parameters.get(name)
        if parameter is None:
            raise contract_error(
                "E-SCHEMA-001", path, "a binding for a declared parameter", name,
                stage="problem",
            )
        result[name] = _project_binding(parameter, binding, child_pointer(path, name))
    return result


def _project_dataclass(value: Any, path: str) -> dict[str, Any]:
    kind = type(value)
    result: dict[str, Any] = {"__type__": kind.__name__}
    unit_fields = _UNIT_FIELDS.get(kind, frozenset())
    sorted_fields = _SORTED_COLLECTIONS.get(kind, frozenset())
    for item in fields(value):
        field_path = child_pointer(path, item.name)
        raw = getattr(value, item.name)
        if item.name in unit_fields:
            projected = None if raw is None else _project_unit(raw, field_path)
        elif kind is ApproximationRecord and item.name == "units":
            projected = (
                None
                if raw is None
                else {
                    name: _project_unit(expression, child_pointer(field_path, name))
                    for name, expression in raw.items()
                }
            )
        elif kind is ProblemSpec and item.name == "parameter_bindings":
            projected = _project_bindings(value, raw, field_path)
        elif item.name in sorted_fields:
            projected = _ordered_collection(
                raw, field_path, require_unique=kind is ProblemSpec and item.name == "approximations"
            )
            projected = [
                _project_value(element, f"{field_path}/{index}")
                for index, element in enumerate(projected)
            ]
        else:
            projected = _project_value(raw, field_path)
        result[item.name] = projected
    return result


__all__ = [
    "PROFILE",
    "SUPPORTED_PROFILES",
    "semantic_digest",
    "semantic_form",
]
