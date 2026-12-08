"""Strict v1 exchange envelope for pure-data Cytoweave declarations.

The v1 envelope is ``{"schema_version": "1.0.0", "kind": ..., "payload": ...}``.
Three kinds are registered: ``RateDAG`` (the first exchange slice) and the two
declaration kinds ``ModelSpec`` / ``ProblemSpec`` (the 2026-12 unfreeze-F
slice).  This module implements the exchange promise of the 2026-12
development plan (WP-4) and the serialization invariants
``INV-36/39/40/42/43/47/48``: every supported declaration is encoded and
decoded losslessly, and every input that is not exactly a supported form is
rejected with a locatable :class:`ContractError` instead of being silently
coerced.  Round-tripping is checked by evaluation and by the existing external
``canonical_json``/``stable_digest``; the envelope never self-hashes.

Strictness contract
-------------------
* duplicate object keys are rejected at every nesting level (a plain JSON
  object cannot even represent them, so this is checked on the raw text);
* ``NaN``, ``Infinity`` and ``-Infinity`` are rejected, floats must be
  finite, and integers must fit the JSON safe range ``abs(n) <= 2**53 - 1``;
* every string and mapping key must be valid UTF-8 and already NFC; lone
  surrogates and other invalid unicode are rejected;
* the envelope, the DAG record and every node record are field-whitelisted;
  unknown fields are rejected rather than silently dropped;
* a declaration payload is the canonical ``"__type__"``-tagged structure
  produced by :func:`cytoweave.specs._canonical_value`.  Decoding maps a
  ``"__type__"`` name only through a *static local* whitelist of spec
  dataclasses (unknown tags are rejected) plus a per-class field whitelist;
  payload content can never import, resolve or construct anything else.
  ``"__type__"`` is therefore a reserved machine key in a declaration
  payload: a hand-written user mapping cannot smuggle a tag through it;
* a ``RateDAG`` record nested in a declaration (e.g.
  ``ReactionSpec.rate_dag``) is decoded through the same strict DAG reader as
  the ``RateDAG`` envelope; a ``Unit`` is encoded as its canonical expression
  string; inline arrays are not resolved -- ``values_ref``-style declarations
  stay external references and nothing is ever loaded by URI;
* after reconstruction the declaration is validated with ``validate_model`` /
  ``validate_problem``; an invalid declaration raises
  ``ContractError(report)`` whose JSON-Pointer paths are all rooted at
  ``/payload``.  Nothing in the payload is executed, imported or "patched"
  into a valid form.

Compatibility
-------------
``RateDAG.from_json`` keeps accepting legacy bare ``RateDAG`` text (the
record emitted by ``RateDAG.to_dict()``/``to_json()``) but routes it through
the same strict reader as the v1 envelope: duplicate keys, non-finite
numbers, non-NFC strings, unsafe integers and unknown fields are now
reported instead of silently dropped.  ``RateDAG.from_dict`` routes an
already-materialized mapping through the *same* strict payload validator
(``decode_rate_dag_payload``), so a typo cannot be silently dropped on the
mapping path only.  ``RateNode.from_dict`` is strict by default as well: it
applies the same strict tree prechecks and the *same* node-record reader
with JSON-Pointer paths rooted at the node (``/typo`` instead of
``/nodes/0/typo``), so a misspelled node field is rejected consistently at
both levels; ``strict=False`` is a deprecated escape hatch that keeps the
old lenient behaviour.  The optional ``kind`` field keeps its legacy default
of ``"RateDAG"`` for bare text; inside the v1 envelope it is required.

Declaration slice (2026-12)
---------------------------
``encode_declaration(spec)`` / ``decode_declaration(text)`` are the public
declaration API; ``decode_envelope``/``encode_envelope`` keep their existing
``RateDAG`` behaviour and now also dispatch the two declaration kinds.
``encode_declaration`` refuses to emit a payload that its own decoder would
reject (reserved ``__type__`` tags inside user data, non-finite/unsafe
numbers, non-NFC text) but it does not promote a declaration to "valid":
semantic validation happens on read, so an invalid declaration can be encoded
and is rejected when decoded.

Migration (non-claim)
---------------------
Only ``schema_version == "1.0.0"`` is supported.  Unknown versions and kinds
are rejected outright: there is no automatic migration of pre-envelope or
future-format text, no version negotiation and no in-place upgrade.  A future
format must be published as a new envelope and any migration performed by an
explicit, versioned tool -- this codec owns neither.

Non-claims
----------
This is a deterministic strict-JSON subset, not RFC 8785 (JCS): number
spelling is not canonicalized (out-of-range integers are rejected rather
than re-spelled), strings are not re-normalized, and object keys are sorted
by Python's Unicode code-point order.  Digests therefore remain external
manifest data; this codec does not claim cross-language canonical digests.
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections.abc import Mapping
from dataclasses import MISSING, fields as dataclass_fields
from functools import partial
from typing import TYPE_CHECKING, Any

from . import specs as _specs
from ._jsonptr import child_pointer, join_pointer
from .errors import ContractError, Diagnostic, ValidationReport, contract_fail

if TYPE_CHECKING:  # pragma: no cover - typing only, keeps rates<->serialization acyclic
    from .rates import RateDAG
    from .specs import ModelSpec, ProblemSpec

__all__ = [
    "DECLARATION_KINDS",
    "SAFE_INTEGER_LIMIT",
    "SCHEMA_VERSION",
    "SUPPORTED_KINDS",
    "decode_declaration",
    "decode_envelope",
    "decode_rate_dag_payload",
    "decode_rate_dag_text",
    "encode_declaration",
    "encode_envelope",
]

SCHEMA_VERSION = "1.0.0"
SAFE_INTEGER_LIMIT = 2**53 - 1
DECLARATION_KINDS = ("ModelSpec", "ProblemSpec")
SUPPORTED_KINDS = ("RateDAG",) + DECLARATION_KINDS

# Diagnostics raised by this codec describe an inbound declaration at the
# problem boundary, so they are staged as ``problem`` (INV-36/47/48).
_STAGE = "problem"
_BLOCKING_SCOPE = "problem"

_ENVELOPE_FIELDS = frozenset({"schema_version", "kind", "payload"})
_DAG_FIELDS = frozenset({"kind", "nodes", "output", "metadata"})
_DAG_REQUIRED_ENVELOPE = ("kind", "nodes", "output")
_DAG_REQUIRED_LEGACY = ("nodes", "output")
_NODE_FIELDS = frozenset({"id", "op", "params", "dependencies", "unit", "metadata"})
_NODE_REQUIRED = ("id", "op")
_REFLECTIVE_KEY = "__type__"
_DAG_RECORD_KEYS = frozenset({"kind", "nodes", "output", "metadata"})

# Static, closed whitelist of the spec dataclasses reachable from a
# ``ModelSpec``/``ProblemSpec`` declaration.  A payload ``__type__`` value is
# only ever looked up in this local table: the decoder never imports, resolves
# or evaluates a type named by the payload.  ``RateDAG`` is not listed because
# its canonical form is its public ``to_dict()`` record, which is decoded by
# the dedicated DAG reader; ``Unit`` is encoded as its canonical expression
# string and therefore needs no tag either.
_DECLARATION_TYPES: dict[str, type] = {
    "ApproximationRecord": _specs.ApproximationRecord,
    "ConstraintSpec": _specs.ConstraintSpec,
    "DAEInitial": _specs.DAEInitial,
    "DensityInitial": _specs.DensityInitial,
    "EntitySpec": _specs.EntitySpec,
    "FieldInitial": _specs.FieldInitial,
    "HistoryInitial": _specs.HistoryInitial,
    "InterventionDirective": _specs.InterventionDirective,
    "InterventionSpec": _specs.InterventionSpec,
    "JointInitial": _specs.JointInitial,
    "ModelBlock": _specs.ModelBlock,
    "ModelSpec": _specs.ModelSpec,
    "ObservationKernel": _specs.ObservationKernel,
    "ObservationSpec": _specs.ObservationSpec,
    "ParameterSpec": _specs.ParameterSpec,
    "ProblemSpec": _specs.ProblemSpec,
    "ReactionSpec": _specs.ReactionSpec,
    "RegulationSpec": _specs.RegulationSpec,
    "ScheduledEvent": _specs.ScheduledEvent,
    "StateInitial": _specs.StateInitial,
    "UnknownTermSpec": _specs.UnknownTermSpec,
    "VariableSpec": _specs.VariableSpec,
}
_KIND_TYPES: dict[str, type] = {
    "ModelSpec": _specs.ModelSpec,
    "ProblemSpec": _specs.ProblemSpec,
}


class _RecordShape:
    """Immutable per-class field whitelist derived from the local dataclass."""

    __slots__ = ("fields", "required")

    def __init__(self, cls: type) -> None:
        declared = dataclass_fields(cls)
        self.fields = frozenset(item.name for item in declared)
        self.required = tuple(
            item.name
            for item in declared
            if item.default is MISSING and item.default_factory is MISSING
        )


_DECLARATION_SHAPES: dict[str, _RecordShape] = {
    name: _RecordShape(cls) for name, cls in _DECLARATION_TYPES.items()
}


# ---------------------------------------------------------------------------
# Deterministic diagnostic helpers


_fail = partial(contract_fail, stage=_STAGE)


def _repath(error: ContractError, prefix: str) -> ContractError:
    """Return ``error`` with every diagnostic path re-rooted under ``prefix``.

    ``RateNode``/``RateDAG`` validation reports paths relative to the bare DAG
    record; an envelope needs them relative to the full document.
    """

    diagnostics = tuple(
        Diagnostic(
            code=item.code,
            severity=item.severity,
            stage=_STAGE,
            path=join_pointer(prefix, item.path),
            object_ref=item.object_ref,
            expected=item.expected,
            actual=item.actual,
            blocking_scope=_BLOCKING_SCOPE,
            claim_ids=item.claim_ids,
            remedy=item.remedy,
        )
        for item in error.report.diagnostics
    )
    return ContractError(ValidationReport(diagnostics))


# ---------------------------------------------------------------------------
# Strict JSON decoding


class _ObjectPairs:
    """Raw ``[(key, value), ...]`` pairs so duplicate keys stay observable."""

    __slots__ = ("pairs",)

    def __init__(self, pairs: list[tuple[str, Any]]) -> None:
        self.pairs = pairs


class _NonFiniteConstant:
    """Sentinel returned by ``parse_constant`` so the bad token can be located."""

    __slots__ = ("token",)

    def __init__(self, token: str) -> None:
        self.token = token


def _coerce_text(text: Any) -> str:
    if isinstance(text, str):
        return text
    if isinstance(text, (bytes, bytearray)):
        try:
            return bytes(text).decode("utf-8")
        except UnicodeDecodeError:
            _fail("E-SERIAL-001", "", "UTF-8 encoded JSON bytes", "invalid UTF-8 byte sequence")
    _fail(
        "E-SERIAL-001",
        "",
        "JSON text as a str or UTF-8 encoded bytes",
        type(text).__name__,
        remedy="Pass the exact UTF-8 text produced by encode_envelope() or to_json().",
    )


def _check_text(value: str, path: str, role: str) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        _fail(
            "E-SERIAL-001",
            path,
            f"a valid UTF-8 {role}",
            "invalid unicode or a lone surrogate",
            remedy="Encode text as valid Unicode; escaped surrogates are never normalized.",
        )
    if not unicodedata.is_normalized("NFC", value):
        _fail(
            "E-SERIAL-001",
            path,
            f"an NFC-normalized {role}",
            value,
            remedy="Normalize the declaration to Unicode NFC before exchange; the decoder does not rewrite it.",
        )


def _check_key(key: Any, path: str, *, allow_reflective: bool = False) -> None:
    if not isinstance(key, str):
        _fail(
            "E-SERIAL-001",
            path,
            "string mapping keys",
            type(key).__name__,
            remedy="JSON object keys must be strings.",
        )
    _check_text(key, path, "mapping key")
    if key == _REFLECTIVE_KEY and not allow_reflective:
        _fail(
            "E-SCHEMA-001",
            path,
            "no reflective type tag",
            _REFLECTIVE_KEY,
            remedy="Envelope payloads are pure data: __type__ tags, imports and callables are never loaded.",
        )


def _strict_tree(value: Any, path: str) -> Any:
    """Validate one payload tree with the module's single strict JSON subset.

    ``value`` may be an already-materialized mapping/sequence tree (the
    ``from_dict``/encode path) or the raw ``_ObjectPairs`` tree produced by
    the text parser.  Both entry points therefore run exactly one validator
    and report identical error codes and JSON-Pointer paths; duplicate keys
    are only observable through ``_ObjectPairs`` because a materialized
    mapping cannot carry them.
    """

    try:
        return _strict_plain(value, path)
    except RecursionError:
        _fail(
            "E-SERIAL-001",
            path,
            "a payload within the supported nesting depth",
            "too deeply nested",
        )


def _parse_json_text(text: str) -> Any:
    """Parse JSON text into the raw ``_ObjectPairs``/scalar tree.

    Duplicate keys stay observable through ``_ObjectPairs`` and non-finite
    tokens stay observable through ``_NonFiniteConstant``; the tree is *not*
    walked here so a caller can choose the matching strict walker.
    """

    try:
        return json.loads(
            text,
            object_pairs_hook=_ObjectPairs,
            parse_constant=_NonFiniteConstant,
        )
    except json.JSONDecodeError as error:
        _fail(
            "E-SERIAL-001",
            "",
            "a valid UTF-8 JSON document",
            f"line {error.lineno} column {error.colno}",
            remedy="The decoder reports malformed JSON instead of attempting a repair.",
        )
    except RecursionError:
        _fail(
            "E-SERIAL-001",
            "",
            "a JSON document within the supported nesting depth",
            "too deeply nested",
        )
    except ValueError as error:  # e.g. the interpreter's integer-string digit limit
        _fail(
            "E-SERIAL-001",
            "",
            "a valid UTF-8 JSON document",
            type(error).__name__,
            remedy=str(error),
        )


def _load_strict_json(text: str) -> Any:
    """Parse strict JSON text; duplicate keys, bad scalars and bad unicode fail."""

    return _strict_tree(_parse_json_text(text), "")


def _shallow_object(
    value: Any,
    path: str,
    *,
    what: str,
    allow_reflective: bool,
) -> dict[str, Any]:
    """Materialize one JSON object one level deep, checking keys and duplicates.

    Children stay raw so the caller can hand them to the declaration walker or
    the DAG reader, which both report during their own traversal.
    """

    if isinstance(value, _ObjectPairs):
        pairs: Any = value.pairs
    elif isinstance(value, Mapping):
        pairs = value.items()
    else:
        _fail("E-SCHEMA-001", path, what, type(value).__name__)
    result: dict[str, Any] = {}
    for key, item in pairs:
        child = child_pointer(path, key)
        _check_key(key, child, allow_reflective=allow_reflective)
        if key in result:
            _fail(
                "E-SERIAL-001",
                child,
                "a unique object key at every nesting level",
                f"duplicate key {key!r}",
                remedy="Duplicate keys are ambiguous; the decoder never keeps the last value.",
            )
        result[key] = item
    return result


# ---------------------------------------------------------------------------
# Field whitelists and record construction


def _require_fields(
    record: Mapping[str, Any],
    allowed: frozenset[str],
    required: tuple[str, ...],
    path: str,
    *,
    what: str,
) -> None:
    unknown = sorted(set(record) - allowed)
    if unknown:
        _fail(
            "E-SCHEMA-001",
            child_pointer(path, unknown[0]),
            f"one of {sorted(allowed)}",
            f"unknown {what} field",
            remedy="Unknown fields are rejected; they are never dropped and re-digested.",
        )
    missing = sorted(item for item in required if item not in record)
    if missing:
        _fail(
            "E-SCHEMA-001",
            child_pointer(path, missing[0]),
            "a required field (null does not satisfy a required field)",
            "missing",
        )


def _expect_mapping(value: Any, path: str, expected: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail("E-SCHEMA-001", path, expected, type(value).__name__)
    return value


def _decode_node(record: Any, path: str) -> Any:
    """Validate one node record and construct it through the trusted constructor.

    The scalar/string/key prechecks have already run in :func:`_strict_tree`;
    this function adds the node field whitelist, required fields and field
    types, then calls the private constructor in :mod:`cytoweave.rates` so
    the serializer never recurses through ``RateNode.from_dict``.
    """

    from .rates import RateNode

    node = _expect_mapping(record, path, "a node record")
    _require_fields(node, _NODE_FIELDS, _NODE_REQUIRED, path, what="node")
    node_id = node["id"]
    if not isinstance(node_id, str) or not node_id:
        _fail("E-SERIAL-001", child_pointer(path, "id"), "a non-empty NFC string node ID", node_id)
    op = node["op"]
    if not isinstance(op, str) or not op:
        _fail("E-SERIAL-001", child_pointer(path, "op"), "a registered operator name", op)
    params = _expect_mapping(node.get("params", {}), child_pointer(path, "params"), "an object of operator parameters")
    dependencies = node.get("dependencies", [])
    if not isinstance(dependencies, list):
        _fail(
            "E-SCHEMA-001",
            child_pointer(path, "dependencies"),
            "an array of declared node IDs",
            type(dependencies).__name__,
        )
    for index, dependency in enumerate(dependencies):
        if not isinstance(dependency, str):
            _fail(
                "E-SCHEMA-001",
                child_pointer(child_pointer(path, "dependencies"), index),
                "a node ID string",
                type(dependency).__name__,
            )
    unit = node.get("unit")
    if unit is not None and not isinstance(unit, str):
        _fail(
            "E-SCHEMA-001",
            child_pointer(path, "unit"),
            "a unit string or null (the operator declares an optional unit)",
            type(unit).__name__,
        )
    metadata = _expect_mapping(node.get("metadata", {}), child_pointer(path, "metadata"), "an object of user metadata")
    payload = {
        "id": node_id,
        "op": op,
        "params": dict(params),
        "dependencies": list(dependencies),
        "unit": unit,
        "metadata": dict(metadata),
    }
    try:
        return RateNode._from_trusted_record(payload)
    except ContractError as error:
        raise _repath(error, path) from None
    except (TypeError, ValueError) as error:  # defensive: construction must not leak Python errors
        _fail(
            "E-SCHEMA-001",
            path,
            "a valid node record",
            type(error).__name__,
            remedy=str(error),
        )


def _decode_dag_record(record: Any, path: str, *, require_kind: bool) -> Any:
    from .rates import RateDAG

    dag = _expect_mapping(record, path, "a RateDAG record")
    _require_fields(
        dag,
        _DAG_FIELDS,
        _DAG_REQUIRED_ENVELOPE if require_kind else _DAG_REQUIRED_LEGACY,
        path,
        what="RateDAG",
    )
    kind = dag.get("kind", "RateDAG")
    if not isinstance(kind, str):
        _fail("E-SCHEMA-001", child_pointer(path, "kind"), "the declaration kind RateDAG", type(kind).__name__)
    if kind != "RateDAG":
        _fail("E-SCHEMA-001", child_pointer(path, "kind"), "the supported declaration kind RateDAG", kind)

    nodes_value = dag["nodes"]
    if not isinstance(nodes_value, list):
        _fail(
            "E-SCHEMA-001",
            child_pointer(path, "nodes"),
            "an array of node records",
            type(nodes_value).__name__,
        )
    output = dag["output"]
    if not isinstance(output, str) or not output:
        _fail(
            "E-SERIAL-001",
            child_pointer(path, "output"),
            "a non-empty NFC node ID",
            output,
        )
    metadata = _expect_mapping(dag.get("metadata", {}), child_pointer(path, "metadata"), "an object of user metadata")

    nodes = tuple(
        _decode_node(node, child_pointer(child_pointer(path, "nodes"), index))
        for index, node in enumerate(nodes_value)
    )
    try:
        return RateDAG(nodes, output, dict(metadata))
    except ContractError as error:
        raise _repath(error, path) from None
    except (TypeError, ValueError) as error:  # defensive: construction must not leak Python errors
        _fail(
            "E-SCHEMA-001",
            path,
            "a valid RateDAG record",
            type(error).__name__,
            remedy=str(error),
        )


# ---------------------------------------------------------------------------
# Public API


def _decode_envelope_document(text: Any) -> tuple[dict[str, Any], str]:
    """Parse and check the exact three-field v1 envelope; return (envelope, kind)."""

    raw = _parse_json_text(_coerce_text(text))
    document = _shallow_object(
        raw,
        "",
        what="an envelope object",
        allow_reflective=False,
    )
    _require_fields(document, _ENVELOPE_FIELDS, tuple(_ENVELOPE_FIELDS), "", what="envelope")
    version = _strict_plain(document["schema_version"], "/schema_version")
    if not isinstance(version, str) or version != SCHEMA_VERSION:
        _fail(
            "E-SCHEMA-001",
            "/schema_version",
            f"the supported schema version {SCHEMA_VERSION!r}",
            version,
            remedy="Unknown versions are rejected outright; no migration is faked.",
        )
    kind = _strict_plain(document["kind"], "/kind")
    if not isinstance(kind, str) or kind not in SUPPORTED_KINDS:
        _fail(
            "E-SCHEMA-001",
            "/kind",
            f"one of the supported kinds {list(SUPPORTED_KINDS)}",
            kind,
        )
    return document, kind


def decode_envelope(text: str) -> RateDAG | ModelSpec | ProblemSpec:
    """Decode a strict v1 exchange envelope of any registered kind.

    Only ``schema_version == "1.0.0"`` is supported.  ``kind == "RateDAG"``
    reaches the strict DAG reader; ``kind == "ModelSpec"``/``"ProblemSpec"``
    reaches :func:`decode_declaration`'s strict declaration reader (the
    payload must be the canonical ``__type__``-tagged declaration and is
    revalidated with ``validate_model``/``validate_problem``).  Unknown fields,
    duplicate keys, non-finite numbers, unsafe integers, non-NFC/invalid
    unicode, missing required fields, unknown operators and unknown
    ``__type__`` tags are rejected with a :class:`ContractError` whose
    diagnostics carry JSON-Pointer paths relative to the whole document.
    """

    document, kind = _decode_envelope_document(text)
    if kind == "RateDAG":
        payload = _strict_tree(document["payload"], "/payload")
        return _decode_dag_record(payload, "/payload", require_kind=True)
    return _decode_declaration_payload(document["payload"], "/payload", kind)


def decode_declaration(text: str) -> ModelSpec | ProblemSpec:
    """Decode a strict v1 ``ModelSpec``/``ProblemSpec`` declaration envelope.

    The payload must be the canonical ``__type__``-tagged declaration produced
    by ``canonical_json``/``_canonical_value``.  Decoding dispatches only
    through the static local class whitelist and the per-class field
    whitelists, rejects duplicate keys, unknown fields, unknown ``__type__``
    names, non-finite numbers, integer outside the JSON safe range, non-NFC or
    invalid unicode, then reconstructs the dataclasses and runs
    ``validate_model``/``validate_problem``.  An invalid declaration raises
    ``ContractError`` with every diagnostic path rooted at ``/payload``.

    A ``RateDAG`` envelope (``kind == "RateDAG"``) is rejected here; use
    :func:`decode_envelope`.
    """

    document, kind = _decode_envelope_document(text)
    if kind not in DECLARATION_KINDS:
        _fail(
            "E-SCHEMA-001",
            "/kind",
            f"one of the declaration kinds {list(DECLARATION_KINDS)}",
            kind,
            remedy="RateDAG envelopes are served by decode_envelope()/RateDAG.from_json().",
        )
    return _decode_declaration_payload(document["payload"], "/payload", kind)


def decode_rate_dag_payload(payload: Any, *, path: str = "", require_kind: bool = False) -> RateDAG:
    """Validate one already-materialized ``RateDAG`` payload strictly.

    This is the mapping-entry counterpart of :func:`decode_rate_dag_text` and
    the implementation behind ``RateDAG.from_dict``.  It runs the same strict
    subset (field whitelists, NFC strings/keys, safe integers, finite floats,
    reflective ``__type__`` rejection) as the text and envelope readers, so a
    mapping and its JSON spelling are rejected with the same code and
    JSON-Pointer path.  Text-only checks (duplicate raw keys, non-finite JSON
    tokens) have no mapping counterpart because a parsed mapping cannot carry
    them; ``path`` re-roots diagnostics and ``require_kind`` demands the
    record ``kind`` exactly like the v1 envelope.

    ``RateNode.from_dict`` reaches the same node reader through
    :func:`_decode_node` after :func:`_strict_tree`; it therefore reports the
    identical node diagnostics with pointers rooted at the node.
    """

    checked = _strict_tree(payload, path)
    return _decode_dag_record(checked, path, require_kind=require_kind)


def decode_rate_dag_text(text: str) -> RateDAG:
    """Decode legacy bare ``RateDAG`` text through the same strict reader.

    This is the compatibility bridge used by ``RateDAG.from_json``: the
    pre-envelope bare record keeps working, but it no longer gains lossy
    behaviour (duplicate keys, ``NaN``/``Infinity``, unknown fields,
    non-NFC strings and unsafe integers are rejected).  The optional
    ``kind`` field keeps its legacy default; a full v1 envelope is *not*
    accepted here -- use :func:`decode_envelope` for that.
    """

    document = _load_strict_json(_coerce_text(text))
    return _decode_dag_record(document, "", require_kind=False)


def encode_envelope(value: RateDAG) -> str:
    """Encode one ``RateDAG`` as a deterministic strict v1 envelope string.

    The output is UTF-8 text with sorted object keys and compact separators;
    arrays (node order, dependencies order, metadata arrays) keep their
    declared order.  Non-finite numbers, integers outside the JSON safe
    range, non-NFC strings, invalid unicode and reflective ``__type__`` keys
    are rejected instead of being encoded.
    """

    from .rates import RateDAG

    if not isinstance(value, RateDAG):
        _fail(
            "E-SCHEMA-001",
            "",
            "a RateDAG declaration",
            type(value).__name__,
            remedy=(
                "RateDAG envelopes are served by encode_envelope(); "
                "ModelSpec/ProblemSpec use encode_declaration()."
            ),
        )
    document = {
        "schema_version": SCHEMA_VERSION,
        "kind": "RateDAG",
        "payload": value.to_dict(),
    }
    checked = _strict_tree(document, "")
    return json.dumps(
        checked,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def encode_declaration(value: ModelSpec | ProblemSpec) -> str:
    """Encode one ``ModelSpec``/``ProblemSpec`` as a strict v1 envelope string.

    The payload is exactly the canonical ``"__type__"``-tagged structure that
    ``cytoweave.specs._canonical_value`` produces (sorted mappings, declared
    array order, ``Unit`` as its canonical expression, ``RateDAG`` through its
    public ``to_dict``), so the declaration digest is preserved.  The
    canonical tree is then read back through the *same* structural reader as
    :func:`decode_declaration`, so the encoder never emits a payload its own
    decoder would reject (for example an unknown ``__type__`` name smuggled
    into user metadata, an unsafe integer or non-NFC text).

    Encoding does not promote a declaration to "valid": semantic
    ``validate_model``/``validate_problem`` checks run on read, so an invalid
    declaration round-trips as text and is rejected by
    :func:`decode_declaration`.  ``RateDAG`` values use
    :func:`encode_envelope`.
    """

    if type(value) not in (_specs.ModelSpec, _specs.ProblemSpec):
        _fail(
            "E-SCHEMA-001",
            "",
            "a ModelSpec or ProblemSpec declaration",
            type(value).__name__,
            remedy=(
                "Only the two declaration kinds are served here; "
                "RateDAG uses encode_envelope()."
            ),
        )
    kind = "ModelSpec" if type(value) is _specs.ModelSpec else "ProblemSpec"
    try:
        payload = _specs._canonical_value(value)
    except ContractError as error:
        raise _repath(error, "/payload") from None
    document = {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "payload": payload,
    }
    # Self-read: reject reserved-tag ambiguity and any non-canonical content
    # that the full decoder would reject, without running semantic validation.
    decoded = _decode_declaration_payload(payload, "/payload", kind, validate=False)
    try:
        reencoded = _specs._canonical_value(decoded)
    except ContractError as error:
        raise _repath(error, "/payload") from None
    if reencoded != payload:
        _fail(
            "E-SERIAL-001",
            "/payload",
            "a declaration whose canonical form round-trips losslessly",
            "a lossy or ambiguous rendering",
            remedy=(
                "User data must not shadow reserved declaration structure; "
                "exchange only pure-data declarations."
            ),
        )
    return json.dumps(
        document,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _strict_plain(value: Any, path: str) -> Any:
    """Validate and copy one payload tree as deterministic strict-JSON data.

    This is the single strict-subset validator shared by decoding
    (``from_dict``/``from_json``/envelope) and encoding.  Scalars, strings,
    mapping keys and numbers are checked here; field whitelists and record
    construction are separate so both text and mapping entry points reach
    them through the same code.
    """

    if isinstance(value, _ObjectPairs):
        result: dict[str, Any] = {}
        for key, item in value.pairs:
            child = child_pointer(path, key)
            _check_key(key, child)
            if key in result:
                _fail(
                    "E-SERIAL-001",
                    child,
                    "a unique object key at every nesting level",
                    f"duplicate key {key!r}",
                    remedy="Duplicate keys are ambiguous; the decoder never keeps the last value.",
                )
            result[key] = _strict_plain(item, child)
        return result
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            child = child_pointer(path, key)
            _check_key(key, child)
            result[key] = _strict_plain(item, child)
        return result
    if isinstance(value, (list, tuple)):
        return [_strict_plain(item, child_pointer(path, index)) for index, item in enumerate(value)]
    if isinstance(value, str):
        _check_text(value, path, "string")
        return value
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        if abs(value) > SAFE_INTEGER_LIMIT:
            _fail(
                "E-SERIAL-001",
                path,
                f"an integer within the JSON safe range (|n| <= {SAFE_INTEGER_LIMIT})",
                value,
                remedy="Use an external digest array for integers outside the JSON safe range.",
            )
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail("E-NUM-001", path, "a finite JSON number", repr(value))
        return value
    if isinstance(value, _NonFiniteConstant):
        _fail("E-NUM-001", path, "a finite JSON number", value.token)
    _fail(
        "E-SERIAL-001",
        path,
        "JSON-like data composed of mappings, arrays and finite scalars",
        type(value).__name__,
        remedy="Declaration payloads never contain callables, closures, pickles or native objects.",
    )


# ---------------------------------------------------------------------------
# Declaration payload reader (ModelSpec / ProblemSpec)
#
# The declaration payload is the canonical ``__type__``-tagged structure from
# :func:`cytoweave.specs._canonical_value`.  The two helpers below walk that
# tree with the module's strict scalar rules, dispatch ``__type__`` only
# through the static ``_DECLARATION_TYPES`` table, decode a nested ``RateDAG``
# record through the same strict DAG reader as the ``RateDAG`` envelope, and
# then reconstruct local dataclasses.  Nothing is imported, resolved, loaded
# or executed from the payload.
# ---------------------------------------------------------------------------


def _is_rate_dag_record(record: Mapping[str, Any]) -> bool:
    """True only for the public ``RateDAG.to_dict()`` record shape.

    The key set is closed and the discriminator must be exactly ``RateDAG``,
    so a plain user mapping cannot be mistaken for a DAG by an incidental
    ``nodes`` key alone.  A declaration stores a DAG exactly as
    ``canonical_json`` does, which already routes through ``RateDAG.to_dict``.
    """

    return (
        set(record) <= _DAG_RECORD_KEYS
        and record.get("kind") == "RateDAG"
        and "nodes" in record
        and "output" in record
    )


def _decode_declaration_node(value: Any, path: str) -> Any:
    """Decode one declaration sub-tree: tagged dataclass, DAG record or plain JSON."""

    if isinstance(value, (_ObjectPairs, Mapping)):
        record = _shallow_object(
            value,
            path,
            what="a declaration object",
            allow_reflective=True,
        )
        if _REFLECTIVE_KEY in record:
            return _decode_declaration_record(record, path)
        if _is_rate_dag_record(record):
            return decode_rate_dag_payload(record, path=path)
        return {
            key: _decode_declaration_node(item, child_pointer(path, key))
            for key, item in record.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _decode_declaration_node(item, child_pointer(path, index))
            for index, item in enumerate(value)
        ]
    return _strict_plain(value, path)


def _decode_declaration_record(record: Mapping[str, Any], path: str) -> Any:
    """Construct one whitelisted spec dataclass from its tagged record."""

    type_name = record[_REFLECTIVE_KEY]
    if not isinstance(type_name, str) or type_name not in _DECLARATION_TYPES:
        _fail(
            "E-SCHEMA-001",
            child_pointer(path, _REFLECTIVE_KEY),
            f"one of the whitelisted declaration types {sorted(_DECLARATION_TYPES)}",
            type_name,
            remedy=(
                "Only locally whitelisted spec dataclasses are reconstructed; "
                "the decoder never imports a type named by the payload."
            ),
        )
    shape = _DECLARATION_SHAPES[type_name]
    unknown = sorted(set(record) - {_REFLECTIVE_KEY} - shape.fields)
    if unknown:
        _fail(
            "E-SCHEMA-001",
            child_pointer(path, unknown[0]),
            f"one of the declared {type_name} fields {sorted(shape.fields)}",
            "unknown declaration field",
            remedy="Unknown fields are rejected; they are never dropped and re-digested.",
        )
    missing = sorted(name for name in shape.required if name not in record)
    if missing:
        _fail(
            "E-SCHEMA-001",
            child_pointer(path, missing[0]),
            "a required declaration field (null does not satisfy a required field)",
            "missing",
        )
    body = {
        name: _decode_declaration_node(record[name], child_pointer(path, name))
        for name in sorted(shape.fields)
        if name in record
    }
    try:
        return _DECLARATION_TYPES[type_name](**body)
    except ContractError as error:
        raise _repath(error, path) from None
    except RecursionError:
        _fail(
            "E-SERIAL-001",
            path,
            "a declaration within the supported nesting depth",
            "too deeply nested",
        )
    except (TypeError, ValueError) as error:  # defensive: construction must not leak Python errors
        _fail(
            "E-SCHEMA-001",
            path,
            f"a constructible {type_name} declaration record",
            type(error).__name__,
            remedy=str(error),
        )


def _decode_declaration_payload(
    payload: Any,
    path: str,
    kind: str,
    *,
    validate: bool = True,
) -> ModelSpec | ProblemSpec:
    """Decode one envelope payload whose ``kind`` is a declaration kind."""

    expected = _KIND_TYPES[kind]
    try:
        if not isinstance(payload, (_ObjectPairs, Mapping)):
            _fail(
                "E-SCHEMA-001",
                path,
                f"a {kind} declaration object tagged with {_REFLECTIVE_KEY}",
                type(payload).__name__,
                remedy=(
                    "The v1 declaration payload is the canonical "
                    "__type__-tagged spec structure."
                ),
            )
        record = _shallow_object(
            payload,
            path,
            what="a tagged declaration object",
            allow_reflective=True,
        )
        if _REFLECTIVE_KEY not in record:
            _fail(
                "E-SCHEMA-001",
                path,
                f"a declaration object tagged {kind!r} via {_REFLECTIVE_KEY}",
                "missing declaration type tag",
                remedy=(
                    "The payload must be the canonical tagged declaration "
                    "structure, not a bare record."
                ),
            )
        value = _decode_declaration_record(record, path)
    except RecursionError:
        _fail(
            "E-SERIAL-001",
            path,
            "a declaration within the supported nesting depth",
            "too deeply nested",
        )
    if type(value) is not expected:
        _fail(
            "E-SCHEMA-001",
            child_pointer(path, _REFLECTIVE_KEY),
            f"the {kind} declaration kind",
            type(value).__name__,
            remedy="Envelope kind and payload __type__ must agree; no kind migration is faked.",
        )
    if not validate:
        return value
    report = (
        _specs.validate_model(value)
        if expected is _specs.ModelSpec
        else _specs.validate_problem(value)
    )
    if not report.ok:
        # Re-root the validator report at /payload and stage inbound failures
        # at the problem boundary (the declaration arrived from outside).
        raise _repath(ContractError(report), path) from None
    return value
