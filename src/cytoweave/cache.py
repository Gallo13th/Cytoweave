"""Opt-in, content-addressed persistent cache for compiled simulation recipes.

This module provides an explicit-directory cache for
:class:`cytoweave.backends.CompiledProblem` objects.

Design boundaries
-----------------
* **Opt-in only.**  :class:`CompileCache` always requires an explicit
  directory; there is no module-level default, singleton or environment
  lookup, and neither :func:`cytoweave.backends.compile` nor
  :func:`cytoweave.backends.simulate` reads or writes this cache.
* **Content addressed.**  ``cache_key = sha256(canonical_json({kind:
  "CompiledProblemCache-v1", resolver_version, compiled_digest}))`` and an
  entry is stored as ``<cache_key>.json``.  The key covers the whole
  compilation recipe through ``CompiledProblem.digest`` (problem/model/
  parent digests, backend, backend version, solver, precision, capability
  fingerprint, output grid, event plan and approximation records).
* **Strict JSON envelope.**  Every file is exactly one
  ``{"schema_version": "1.0.0", "kind": "CompiledProblemCacheEntry",
  "payload": {...}}`` strict JSON document.  The entry is validated against
  field whitelists with JSON-Pointer diagnostics; unknown fields, duplicate
  object keys, truncated/corrupt text, unknown versions, an unsupported
  backend and any recorded digest mismatch are rejected with a
  :class:`ContractError` (``E-REF-001``/``E-SERIAL-001``) instead of being
  silently repaired.
* **Pure data only.**  A cached recipe is rehydrated from canonical JSON that
  contains no code: the payload stores the :class:`ProblemSpec` tree as
  canonical JSON text, the typed trees are decoded through a *static*
  whitelist of declaration dataclasses, and nothing in the payload is ever
  imported, executed, resolved by URI or loaded with :mod:`pickle`/
  :mod:`importlib`.  A compiled product whose problem contains non-data
  values (callables, custom operator objects, unknown dataclasses) cannot be
  pressed into canonical JSON and is rejected at :meth:`CompileCache.put`.
* **Restoration is verified, not trusted.**  Before an entry is written, the
  writer immediately reads its own bytes back through the reader path.  On
  read, the recorded problem/model/parent/compiled digests and the backend
  capability fingerprint are recomputed from the decoded pure-data recipe;
  any mismatch -- including an ``output_grid``/``event_plan``/
  ``approximations`` field that does not agree with the decoded problem -- is
  reported as ``E-REF-001``.  ``output_semantics`` is re-derived from the
  decoded problem instead of being trusted from the file.
* **No claims/identity coupling.**  This module does not import
  :mod:`cytoweave.claims` or :mod:`cytoweave.identity` and never runs
  simulation, fitting or identifiability checks.

Known limitations (deliberate)
--------------------------------------------------------
* Single-writer assumption: no cross-process lock is taken; atomic
  ``os.replace`` publication is the only concurrency guarantee (last writer
  wins, a concurrent reader sees either the old or the new complete file).
* No eviction, size cap or garbage collection.
* No cross-version migration: an entry written by another
  ``resolver_version`` or another ``BACKEND_VERSION`` is rejected, never
  converted.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NoReturn

from . import specs as _specs
# ``_output_semantics`` is the single deterministic projection used by
# ``compile``; the cache re-derives it from the decoded problem instead of
# trusting a stored copy (``CompiledProblem.digest`` deliberately excludes it).
from .backends import BACKEND_VERSION, CompiledProblem, _output_semantics, backend_capability
from ._jsonptr import child_pointer as _child, join_pointer as _join_path, pointer_token as _pointer_token
from .errors import ContractError, Diagnostic, ValidationReport, contract_error, freeze_value
from .rates import RateDAG
# Reuse the strict envelope reader (duplicate keys, non-finite tokens, NFC,
# safe integers) from the v1 serialization slice instead of a second copy.
from .serialization import SAFE_INTEGER_LIMIT, _load_strict_json
from .specs import ProblemSpec, canonical_json, stable_digest

__all__ = ["CompileCache"]

CACHE_SCHEMA_VERSION = "1.0.0"
CACHE_KIND = "CompiledProblemCacheEntry"
CACHE_KEY_KIND = "CompiledProblemCache-v1"

_STAGE = "run"
_BLOCKING_SCOPE = "run"

_CACHE_KEY_RE = re.compile(r"[0-9a-f]{64}")
_ENTRY_FILE_RE = re.compile(r"([0-9a-f]{64})\.json")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_TEMP_PREFIX = ".cytoweave-cache-"
_TEMP_SUFFIX = ".tmp"

_ENVELOPE_FIELDS = frozenset({"schema_version", "kind", "payload"})
_PAYLOAD_FIELDS = frozenset({
    "approximations",
    "backend",
    "backend_version",
    "cache_key",
    "capability_fingerprint",
    "compiled_digest",
    "created_by_version",
    "event_plan",
    "model_digest",
    "output_grid",
    "parent_digest",
    "precision",
    "problem",
    "problem_digest",
    "resolver_version",
    "solver",
})
_PAYLOAD_REQUIRED = tuple(sorted(_PAYLOAD_FIELDS))
_SUPPORTED_PRECISIONS = frozenset({"float64", "float32"})

# Static, closed whitelist of pure-data declaration records that may appear in a
# cached recipe.  Payload content is only ever mapped onto one of these local
# classes; a ``__type__`` value that is not in this table is rejected, so the
# cache can never import or execute a type named by the file.  RateDAG records
# are decoded through their own strict reader and are therefore not listed.
_TYPED_SPEC_NAMES = (
    "ApproximationRecord",
    "ConstraintSpec",
    "DAEInitial",
    "DensityInitial",
    "EntitySpec",
    "FieldInitial",
    "HistoryInitial",
    "InterventionDirective",
    "InterventionSpec",
    "JointInitial",
    "ModelBlock",
    "ModelSpec",
    "ObservationKernel",
    "ObservationSpec",
    "ParameterSpec",
    "ProblemSpec",
    "ReactionSpec",
    "RegulationSpec",
    "ScheduledEvent",
    "StateInitial",
    "UnknownTermSpec",
    "VariableSpec",
)
_TYPED_SPECS: Mapping[str, type] = {
    name: getattr(_specs, name) for name in _TYPED_SPEC_NAMES
}


# ---------------------------------------------------------------------------
# Locatable failures
# ---------------------------------------------------------------------------


def _fail(
    code: str,
    path: str,
    expected: Any,
    actual: Any,
    *,
    origin: Any = None,
    remedy: str = "",
) -> NoReturn:
    raise contract_error(
        code,
        path,
        expected,
        actual,
        stage=_STAGE,
        object_ref=str(origin) if origin is not None else None,
        blocking_scope=_BLOCKING_SCOPE,
        remedy=remedy,
    )


def _origin(error: ContractError, prefix: str, origin: Any) -> ContractError:
    """Re-root an existing report under ``prefix`` and attach the entry path."""

    diagnostics = tuple(
        Diagnostic(
            code=item.code,
            severity=item.severity,
            stage=_STAGE,
            path=_join_path(prefix, item.path),
            object_ref=str(origin) if origin is not None else item.object_ref,
            expected=item.expected,
            actual=item.actual,
            blocking_scope=_BLOCKING_SCOPE,
            claim_ids=item.claim_ids,
            remedy=item.remedy,
        )
        for item in error.report.diagnostics
    )
    return ContractError(ValidationReport(diagnostics))


def _require_fields(
    record: Mapping[str, Any],
    allowed: frozenset[str],
    required: tuple[str, ...],
    path: str,
    *,
    what: str,
    origin: Any,
) -> None:
    unknown = sorted(set(record) - allowed)
    if unknown:
        _fail(
            "E-REF-001",
            _child(path, unknown[0]),
            f"one of {sorted(allowed)}",
            f"unknown {what} field",
            origin=origin,
            remedy="Unknown fields are rejected; they are never dropped and re-digested.",
        )
    for name in required:
        if name not in record:
            _fail(
                "E-REF-001",
                _child(path, name),
                "a required field",
                "missing",
                origin=origin,
                remedy="A cache entry is never reconstructed from a partial payload.",
            )


# ---------------------------------------------------------------------------
# Cache key and canonical JSON
# ---------------------------------------------------------------------------


def _cache_key(compiled_digest: str, resolver_version: str) -> str:
    """Return the SHA-256 content address of one compilation recipe."""

    return stable_digest({
        "kind": CACHE_KEY_KIND,
        "resolver_version": resolver_version,
        "compiled_digest": compiled_digest,
    })


def _canonical_text(value: Any, path: str, origin: Any) -> str:
    """Canonicalize one pure-data value, re-rooting any diagnostic at ``path``."""

    try:
        return canonical_json(value)
    except ContractError as error:
        raise _origin(error, path, origin) from None


# ---------------------------------------------------------------------------
# Strict canonical-JSON reader for the typed payload strings
#
# The envelope itself is parsed by ``serialization._load_strict_json`` (which
# rejects duplicate keys and non-finite JSON tokens).  The problem/event/
# approximation/solver values are stored as canonical JSON *text* so a generic
# strict reader never interprets a ``__type__``-tagged tree; that inner text
# still needs the same duplicate-key and non-finite checks, which is why the
# small pair-collecting reader below exists.
# ---------------------------------------------------------------------------


class _Pairs:
    """Raw ``[(key, value), ...]`` pairs so duplicate keys stay observable."""

    __slots__ = ("pairs",)

    def __init__(self, pairs: list[tuple[str, Any]]) -> None:
        self.pairs = pairs


class _NonFiniteConstant:
    """Sentinel returned by ``parse_constant`` so the bad token can be located."""

    __slots__ = ("token",)

    def __init__(self, token: str) -> None:
        self.token = token


def _materialize(value: Any, path: str, origin: Any) -> Any:
    if isinstance(value, _Pairs):
        record: dict[str, Any] = {}
        for key, item in value.pairs:
            child = _child(path, key)
            if key in record:
                _fail(
                    "E-SERIAL-001",
                    child,
                    "a unique object key at every nesting level",
                    f"duplicate key {key!r}",
                    origin=origin,
                    remedy="Duplicate keys are ambiguous; the reader never keeps the last value.",
                )
            record[key] = _materialize(item, child, origin)
        return record
    if isinstance(value, _NonFiniteConstant):
        _fail("E-SERIAL-001", path, "a finite JSON number", value.token, origin=origin)
    if isinstance(value, Mapping):
        return {key: _materialize(item, _child(path, key), origin) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_materialize(item, _child(path, index), origin) for index, item in enumerate(value)]
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        if abs(value) > SAFE_INTEGER_LIMIT:
            _fail("E-SERIAL-001", path, "an integer within the JSON safe range", value, origin=origin)
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail("E-SERIAL-001", path, "a finite JSON number", repr(value), origin=origin)
        return value
    _fail(
        "E-SERIAL-001",
        path,
        "JSON-like data composed of mappings, arrays and finite scalars",
        type(value).__name__,
        origin=origin,
    )


def _load_canonical_json(text: Any, path: str, origin: Any) -> Any:
    if not isinstance(text, str):
        _fail("E-SERIAL-001", path, "canonical JSON text stored as a string", type(text).__name__, origin=origin)
    try:
        parsed = json.loads(text, object_pairs_hook=_Pairs, parse_constant=_NonFiniteConstant)
    except json.JSONDecodeError as error:
        _fail(
            "E-SERIAL-001",
            path,
            "a valid canonical JSON document",
            f"line {error.lineno} column {error.colno}",
            origin=origin,
            remedy="The reader reports malformed JSON instead of attempting a repair.",
        )
    except RecursionError:
        _fail(
            "E-SERIAL-001", path,
            "a JSON document within the supported nesting depth", "too deeply nested",
            origin=origin,
        )
    except (TypeError, ValueError) as error:  # e.g. the interpreter integer-string limit
        _fail(
            "E-SERIAL-001", path,
            "a valid canonical JSON document", type(error).__name__,
            origin=origin, remedy=str(error),
        )
    return _materialize(parsed, path, origin)


def _decode_typed(value: Any, path: str, *, code: str, origin: Any) -> Any:
    """Decode one canonical-JSON tree through the static declaration whitelist."""

    if isinstance(value, Mapping):
        if "__type__" in value:
            type_name = value["__type__"]
            body = {
                key: _decode_typed(item, _child(path, key), code=code, origin=origin)
                for key, item in value.items()
                if key != "__type__"
            }
            record_type = _TYPED_SPECS.get(type_name) if isinstance(type_name, str) else None
            if record_type is None:
                _fail(
                    code,
                    path,
                    f"one of the whitelisted pure-data declaration records {sorted(_TYPED_SPECS)}",
                    type_name,
                    origin=origin,
                    remedy=(
                        "Only locally whitelisted declaration dataclasses are decoded; "
                        "the cache never imports a type named by the payload."
                    ),
                )
            try:
                return record_type(**body)
            except ContractError as error:
                _fail(
                    code,
                    path,
                    f"a decodable {type_name} record",
                    "; ".join(item.code for item in error.report.errors),
                    origin=origin,
                    remedy="A cached declaration that no longer constructs is rejected, not partially repaired.",
                )
            except (TypeError, ValueError) as error:
                _fail(
                    code, path,
                    f"a decodable {type_name} record", type(error).__name__,
                    origin=origin, remedy=str(error),
                )
        if _is_rate_dag_record(value):
            try:
                return RateDAG.from_dict(value)
            except ContractError as error:
                _fail(
                    code,
                    path,
                    "a valid RateDAG record",
                    "; ".join(item.code for item in error.report.errors),
                    origin=origin,
                )
        return {key: _decode_typed(item, _child(path, key), code=code, origin=origin) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_decode_typed(item, _child(path, index), code=code, origin=origin) for index, item in enumerate(value)]
    return value


def _is_rate_dag_record(value: Mapping[str, Any]) -> bool:
    return (
        set(value) <= {"kind", "nodes", "output", "metadata"}
        and value.get("kind") == "RateDAG"
        and "nodes" in value
        and "output" in value
    )


def _decode_canonical_value(text: Any, path: str, *, code: str, origin: Any) -> Any:
    """Decode one stored canonical JSON string and verify a lossless roundtrip."""

    tree = _load_canonical_json(text, path, origin)
    decoded = _decode_typed(tree, path, code=code, origin=origin)
    try:
        reencoded = canonical_json(decoded)
    except ContractError as error:
        raise _origin(error, path, origin) from None
    if reencoded != text:
        _fail(
            code,
            path,
            "the exact canonical JSON text recorded in the entry",
            "a lossy or non-canonical rendering",
            origin=origin,
            remedy="Only values whose canonical JSON round-trips losslessly are cacheable.",
        )
    return decoded


_PROBLEM_PATH = "/payload/problem"


def _decode_problem_text(text: Any, path: str, *, code: str, origin: Any) -> tuple[ProblemSpec, str]:
    """Decode one stored ProblemSpec and return it with its recomputed digest."""

    tree = _load_canonical_json(text, path, origin)
    problem = _decode_typed(tree, path, code=code, origin=origin)
    if not isinstance(problem, ProblemSpec):
        _fail(code, path, "a ProblemSpec record", type(problem).__name__, origin=origin)
    try:
        reencoded = canonical_json(problem)
    except ContractError as error:
        raise _origin(error, path, origin) from None
    from .mechanism import declared
    if declared(problem.model):
        _specs.validate_problem(problem).raise_on_error()
    if reencoded != text:
        _fail(
            code,
            path,
            "the exact canonical ProblemSpec text recorded in the entry",
            "a lossy or non-canonical problem rendering",
            origin=origin,
            remedy="Only pure-data ProblemSpec recipes whose canonical form round-trips are cacheable.",
        )
    try:
        digest = problem.problem_digest
    except ContractError as error:
        raise _origin(error, path, origin) from None
    return problem, digest


def _require_cacheable_problem(problem: Any, expected_digest: str, origin: Any) -> str:
    """Return the canonical problem text, or reject a non pure-data recipe."""

    text = _canonical_text(problem, _PROBLEM_PATH, origin)
    _, digest = _decode_problem_text(text, _PROBLEM_PATH, code="E-SERIAL-001", origin=origin)
    if digest != expected_digest:
        _fail(
            "E-SERIAL-001",
            _PROBLEM_PATH,
            "a ProblemSpec whose canonical form preserves problem_digest",
            "a lossy problem rendering",
            origin=origin,
            remedy="The compiled problem contains values that canonical JSON cannot round-trip; it is not cacheable.",
        )
    return text


# ---------------------------------------------------------------------------
# Entry envelope
# ---------------------------------------------------------------------------


def _require_text(payload: Mapping[str, Any], name: str, origin: Any) -> str:
    value = payload[name]
    if not isinstance(value, str) or not value:
        _fail(
            "E-SERIAL-001",
            _child("/payload", name),
            "a non-empty string",
            type(value).__name__,
            origin=origin,
        )
    return value


def _require_digest(payload: Mapping[str, Any], name: str, origin: Any) -> str:
    value = _require_text(payload, name, origin)
    if _SHA256_RE.fullmatch(value) is None:
        _fail(
            "E-REF-001",
            _child("/payload", name),
            "a lowercase SHA-256 hex digest",
            value,
            origin=origin,
        )
    return value


def _validate_envelope(document: Any, key: str, origin: Any) -> Mapping[str, Any]:
    if not isinstance(document, Mapping):
        _fail(
            "E-REF-001",
            "",
            "a cache entry envelope object",
            type(document).__name__,
            origin=origin,
            remedy="The entry is exactly {schema_version, kind, payload}.",
        )
    _require_fields(
        document, _ENVELOPE_FIELDS, ("schema_version", "kind", "payload"),
        "", what="envelope", origin=origin,
    )
    version = document["schema_version"]
    if not isinstance(version, str) or version != CACHE_SCHEMA_VERSION:
        _fail(
            "E-REF-001",
            "/schema_version",
            f"the supported cache schema version {CACHE_SCHEMA_VERSION!r}",
            version,
            origin=origin,
            remedy="Unknown entry versions are rejected outright; no migration is faked.",
        )
    kind = document["kind"]
    if not isinstance(kind, str) or kind != CACHE_KIND:
        _fail("E-REF-001", "/kind", f"the cache entry kind {CACHE_KIND!r}", kind, origin=origin)
    payload = document["payload"]
    if not isinstance(payload, Mapping):
        _fail("E-REF-001", "/payload", "an entry payload object", type(payload).__name__, origin=origin)
    _require_fields(payload, _PAYLOAD_FIELDS, _PAYLOAD_REQUIRED, "/payload", what="cache entry payload", origin=origin)
    return payload


def _validate_payload_fields(
    payload: Mapping[str, Any], key: str, *, expected_resolver: str | None, origin: Any,
) -> list[float]:
    """Validate entry field types, content address and resolver version."""

    cache_key = _require_digest(payload, "cache_key", origin)
    compiled_digest = _require_digest(payload, "compiled_digest", origin)
    _require_digest(payload, "problem_digest", origin)
    _require_digest(payload, "model_digest", origin)
    _require_digest(payload, "parent_digest", origin)
    _require_digest(payload, "capability_fingerprint", origin)
    backend = _require_text(payload, "backend", origin)
    backend_version = _require_text(payload, "backend_version", origin)
    precision = _require_text(payload, "precision", origin)
    resolver_version = _require_text(payload, "resolver_version", origin)
    _require_text(payload, "created_by_version", origin)
    _require_text(payload, "problem", origin)
    _require_text(payload, "solver", origin)
    _require_text(payload, "event_plan", origin)
    _require_text(payload, "approximations", origin)
    if precision not in _SUPPORTED_PRECISIONS:
        _fail("E-REF-001", "/payload/precision", f"one of {sorted(_SUPPORTED_PRECISIONS)}", precision, origin=origin)
    if expected_resolver is not None and resolver_version != expected_resolver:
        _fail(
            "E-REF-001",
            "/payload/resolver_version",
            f"this cache's resolver version {expected_resolver!r}",
            resolver_version,
            origin=origin,
            remedy="Entries are not migrated across resolver versions; use the matching cache.",
        )
    if backend_version != BACKEND_VERSION:
        _fail(
            "E-REF-001",
            "/payload/backend_version",
            f"the supported backend version {BACKEND_VERSION!r}",
            backend_version,
            origin=origin,
            remedy="A recipe compiled by another backend version is rejected, not migrated.",
        )
    if cache_key != key:
        _fail("E-REF-001", "/payload/cache_key", "the content address of the file name", cache_key, origin=origin)
    if _cache_key(compiled_digest, resolver_version) != key:
        _fail(
            "E-REF-001",
            "/payload/cache_key",
            "a content address recomputed from the recorded compiled digest",
            cache_key,
            origin=origin,
            remedy="The file name no longer matches the recorded recipe; the entry is stale or tampered.",
        )
    grid_value = payload["output_grid"]
    if not isinstance(grid_value, list) or not grid_value:
        _fail(
            "E-SERIAL-001", "/payload/output_grid",
            "a non-empty array of finite numbers", type(grid_value).__name__,
            origin=origin,
        )
    grid: list[float] = []
    for index, item in enumerate(grid_value):
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            _fail(
                "E-SERIAL-001",
                _child("/payload/output_grid", index),
                "a finite number",
                item,
                origin=origin,
            )
        grid.append(float(item))
    if backend not in {"ODE", "DDE", "DAE", "RD_PDE", "SSA", "CLE"}:
        _fail("E-REF-001", "/payload/backend", "a supported backend identifier", backend, origin=origin)
    return grid


def _manifest_row(payload: Mapping[str, Any]) -> dict[str, Any]:
    grid = tuple(float(item) for item in payload["output_grid"])
    return {
        "cache_key": payload["cache_key"],
        "compiled_digest": payload["compiled_digest"],
        "problem_digest": payload["problem_digest"],
        "model_digest": payload["model_digest"],
        "parent_digest": payload["parent_digest"],
        "backend": payload["backend"],
        "backend_version": payload["backend_version"],
        "precision": payload["precision"],
        "output_grid": list(grid),
        "capability_fingerprint": payload["capability_fingerprint"],
        "created_by_version": payload["created_by_version"],
        "resolver_version": payload["resolver_version"],
    }


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------


def _reconstruct_compiled(payload: Mapping[str, Any], grid: list[float], origin: Any) -> CompiledProblem:
    """Rebuild a CompiledProblem from one validated pure-data payload.

    Every recorded digest is recomputed from the decoded recipe; the decoded
    ``output_grid``/``event_plan``/``approximations`` must agree with the
    decoded problem, and ``output_semantics`` is re-derived from the problem
    instead of being trusted from the file.  Any inconsistency is
    ``E-REF-001``.
    """

    backend = payload["backend"]
    try:
        capability = backend_capability(backend)
    except ContractError:
        _fail("E-REF-001", "/payload/backend", "a currently supported backend", backend, origin=origin)
    fingerprint = _require_digest(payload, "capability_fingerprint", origin)
    try:
        current_fingerprint = stable_digest(capability)
    except ContractError as error:
        raise _origin(error, "/payload/capability_fingerprint", origin) from None
    if current_fingerprint != fingerprint:
        _fail(
            "E-REF-001",
            "/payload/capability_fingerprint",
            "the capability fingerprint of the current backend declaration",
            fingerprint,
            origin=origin,
        )

    problem, problem_digest = _decode_problem_text(payload["problem"], _PROBLEM_PATH, code="E-REF-001", origin=origin)
    if problem_digest != payload["problem_digest"]:
        _fail(
            "E-REF-001",
            _PROBLEM_PATH,
            "a problem whose recomputed problem_digest equals the recorded digest",
            problem_digest,
            origin=origin,
        )
    for name in ("problem_digest", "model_digest", "parent_digest"):
        try:
            current = getattr(problem, name)
        except ContractError as error:
            raise _origin(error, _PROBLEM_PATH, origin) from None
        if current != payload[name]:
            _fail(
                "E-REF-001",
                _child("/payload", name),
                f"the recomputed {name} of the decoded problem",
                current,
                origin=origin,
            )

    solver = freeze_value(
        _decode_canonical_value(payload["solver"], "/payload/solver", code="E-REF-001", origin=origin)
    )
    event_plan = _decode_canonical_value(payload["event_plan"], "/payload/event_plan", code="E-REF-001", origin=origin)
    if not isinstance(event_plan, list):
        _fail(
            "E-SERIAL-001", "/payload/event_plan",
            "an array of scheduled events", type(event_plan).__name__,
            origin=origin,
        )
    events = tuple(event_plan)
    approximations_value = _decode_canonical_value(
        payload["approximations"], "/payload/approximations", code="E-REF-001", origin=origin,
    )
    if not isinstance(approximations_value, list):
        _fail(
            "E-SERIAL-001",
            "/payload/approximations",
            "an array of approximation records",
            type(approximations_value).__name__,
            origin=origin,
        )
    approximations = tuple(approximations_value)
    if events != tuple(problem.scheduled_events):
        _fail(
            "E-REF-001",
            "/payload/event_plan",
            "the scheduled events of the decoded problem",
            "a different event plan",
            origin=origin,
            remedy="The stored compiled recipe must agree with the decoded problem.",
        )
    if approximations != tuple(problem.approximations):
        _fail(
            "E-REF-001",
            "/payload/approximations",
            "the approximation records of the decoded problem",
            "different approximation records",
            origin=origin,
            remedy="The stored compiled recipe must agree with the decoded problem.",
        )
    try:
        problem_grid = tuple(float(item) for item in problem.output_grid)
    except (TypeError, ValueError) as error:
        _fail("E-REF-001", _PROBLEM_PATH, "a problem with a numeric output grid", type(error).__name__, origin=origin)
    if problem_grid != tuple(grid):
        _fail(
            "E-REF-001",
            "/payload/output_grid",
            "the output grid of the decoded problem",
            list(grid),
            origin=origin,
            remedy="The stored compiled recipe must agree with the decoded problem.",
        )

    try:
        semantics = _output_semantics(problem, backend, approximations)
    except ContractError as error:
        raise _origin(error, "/payload", origin) from None
    except (KeyError, TypeError, ValueError) as error:
        _fail(
            "E-REF-001", "/payload",
            "a problem that re-derives result output semantics", type(error).__name__,
            origin=origin, remedy=str(error),
        )

    compiled = CompiledProblem(
        problem=problem,
        backend=backend,
        version=payload["backend_version"],
        solver=solver,
        precision=payload["precision"],
        capability=capability,
        capability_fingerprint=fingerprint,
        model_digest=payload["model_digest"],
        problem_digest=payload["problem_digest"],
        parent_digest=payload["parent_digest"],
        output_grid=tuple(grid),
        event_plan=events,
        approximations=approximations,
        output_semantics=semantics,
    )
    try:
        digest = compiled.digest
    except ContractError as error:
        raise _origin(error, "/payload/compiled_digest", origin) from None
    if digest != payload["compiled_digest"]:
        _fail(
            "E-REF-001",
            "/payload/compiled_digest",
            "a compiled recipe whose recomputed digest equals the recorded digest",
            digest,
            origin=origin,
            remedy="The entry is stale or tampered; it is never partially trusted.",
        )
    return compiled


# ---------------------------------------------------------------------------
# Atomic publication
# ---------------------------------------------------------------------------


def _atomic_write(path: Path, text: str) -> None:
    """Publish ``text`` at ``path`` atomically, cleaning up on any failure."""

    handle = None
    temp_path: Path | None = None
    try:
        descriptor, temp_name = tempfile.mkstemp(
            prefix=_TEMP_PREFIX, suffix=_TEMP_SUFFIX, dir=str(path.parent),
        )
        temp_path = Path(temp_name)
        handle = os.fdopen(descriptor, "w", encoding="utf-8", newline="")
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        handle = None
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if handle is not None:
            handle.close()
        if temp_path is not None:
            try:
                temp_path.unlink()
            except FileNotFoundError:  # pragma: no cover - defensive cleanup
                pass


def _created_by_version() -> str:
    from . import __version__

    return str(__version__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class CompileCache:
    """An explicit-directory, content-addressed cache of compiled recipes.

    ``CompileCache(directory, *, resolver_version="1")`` creates ``directory``
    (including missing parents) and stores one ``<cache_key>.json`` entry per
    distinct compilation recipe.  There is no global default directory and no
    singleton: every instance owns exactly the directory it was given, and
    neither ``compile()`` nor ``simulate()`` touches the cache implicitly.

    ``resolver_version`` is part of the content address and of every envelope:
    it identifies the entry/resolution scheme, so an entry written by another
    resolver version is rejected instead of being interpreted by this one.
    """

    def __init__(self, directory: Any, *, resolver_version: str = "1") -> None:
        if not isinstance(directory, (str, os.PathLike)):
            raise TypeError("CompileCache requires an explicit directory path")
        if isinstance(directory, str) and not directory:
            raise ValueError("CompileCache requires a non-empty explicit directory")
        if not isinstance(resolver_version, str) or not resolver_version:
            raise ValueError("resolver_version must be a non-empty string")
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        if not path.is_dir():
            raise NotADirectoryError(f"CompileCache directory is not a directory: {path}")
        self._directory = path
        self._resolver_version = resolver_version

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def resolver_version(self) -> str:
        return self._resolver_version

    def __repr__(self) -> str:  # pragma: no cover - display only
        return f"CompileCache(directory={str(self._directory)!r}, resolver_version={self._resolver_version!r})"

    # -- write ---------------------------------------------------------

    def put(self, compiled: CompiledProblem) -> str:
        """Persist one compiled recipe and return its content-addressed key.

        The written envelope is read back through the same strict reader
        before it is published, so a successful ``put`` is always a
        ``get``-able entry for this Python process.  A recipe whose
        ``ProblemSpec`` contains non pure-data values is rejected with
        ``E-SERIAL-001`` and no file is written.
        """

        if not isinstance(compiled, CompiledProblem):
            _fail("E-SCHEMA-001", "/compiled", "a CompiledProblem", type(compiled).__name__)
        if not isinstance(compiled.problem, ProblemSpec):
            _fail("E-SCHEMA-001", "/compiled/problem", "a ProblemSpec", type(compiled.problem).__name__)
        try:
            compiled_digest = compiled.digest
        except ContractError as error:
            raise _origin(error, "/compiled", None) from None
        key = _cache_key(compiled_digest, self._resolver_version)
        path = self._directory / f"{key}.json"
        problem_text = _require_cacheable_problem(compiled.problem, compiled.problem_digest, path)
        payload = {
            "approximations": _canonical_text(compiled.approximations, "/payload/approximations", path),
            "backend": compiled.backend,
            "backend_version": compiled.version,
            "cache_key": key,
            "capability_fingerprint": compiled.capability_fingerprint,
            "compiled_digest": compiled_digest,
            "created_by_version": _created_by_version(),
            "event_plan": _canonical_text(compiled.event_plan, "/payload/event_plan", path),
            "model_digest": compiled.model_digest,
            "output_grid": [float(item) for item in compiled.output_grid],
            "parent_digest": compiled.parent_digest,
            "precision": compiled.precision,
            "problem": problem_text,
            "problem_digest": compiled.problem_digest,
            "resolver_version": self._resolver_version,
            "solver": _canonical_text(compiled.solver, "/payload/solver", path),
        }
        document = {"schema_version": CACHE_SCHEMA_VERSION, "kind": CACHE_KIND, "payload": payload}
        text = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        restored = self._read_entry(text, key, origin=path)
        if restored.digest != compiled_digest:  # pragma: no cover - defensive
            _fail(
                "E-REF-001",
                "/payload/compiled_digest",
                "the compiled digest of the object being cached",
                restored.digest,
                origin=path,
            )
        _atomic_write(path, text)
        return key

    # -- read ----------------------------------------------------------

    def get(self, cache_key: str) -> CompiledProblem | None:
        """Return the cached recipe for ``cache_key``, or ``None`` if absent.

        A missing entry returns ``None``.  A present entry that is truncated,
        corrupt, written by another resolver/backend version, tampered with or
        missing a required field raises ``ContractError`` carrying the entry
        file as ``object_ref``; it never returns a partial or unverified
        object.
        """

        if not isinstance(cache_key, str):
            raise TypeError("cache keys are strings")
        if _CACHE_KEY_RE.fullmatch(cache_key) is None:
            _fail(
                "E-REF-001",
                "/cache_key",
                "a lowercase SHA-256 hex cache key",
                cache_key,
                remedy="Cache keys are the SHA-256 content addresses returned by CompileCache.put.",
            )
        path = self._directory / f"{cache_key}.json"
        try:
            with open(path, "rb") as handle:
                data = handle.read()
        except FileNotFoundError:
            return None
        except OSError as error:
            _fail(
                "E-REF-001",
                "",
                "a readable cache entry file",
                type(error).__name__,
                origin=path,
                remedy=str(error),
            )
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            _fail(
                "E-SERIAL-001",
                "",
                "UTF-8 encoded cache entry text",
                "invalid UTF-8 byte sequence",
                origin=path,
                remedy="The entry is not a text JSON document; it is rejected, never loaded as native code.",
            )
        return self._read_entry(text, cache_key, origin=path)

    def manifest(self) -> tuple[dict[str, Any], ...]:
        """Return deterministic metadata rows for every valid entry on disk.

        Rows are sorted by ``cache_key`` and contain only JSON-safe scalar
        values (the large canonical recipe strings are not repeated).  Rows
        are validated against the envelope and content address; a corrupt
        entry raises ``ContractError`` instead of being skipped silently.
        Non-entry files (temporary files, unrelated names) are ignored.
        """

        try:
            names = sorted(os.listdir(self._directory))
        except FileNotFoundError:  # pragma: no cover - directory is created eagerly
            return ()
        rows: list[dict[str, Any]] = []
        for name in names:
            match = _ENTRY_FILE_RE.fullmatch(name)
            if match is None:
                continue
            key = match.group(1)
            path = self._directory / name
            try:
                data = path.read_bytes()
            except OSError as error:
                _fail(
                    "E-REF-001", "", "a readable cache entry file",
                    type(error).__name__, origin=path, remedy=str(error),
                )
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                _fail(
                    "E-SERIAL-001",
                    "",
                    "UTF-8 encoded cache entry text",
                    "invalid UTF-8 byte sequence",
                    origin=path,
                )
            try:
                document = _load_strict_json(text)
            except ContractError as error:
                raise _origin(error, "", path) from None
            payload = _validate_envelope(document, key, path)
            _validate_payload_fields(payload, key, expected_resolver=None, origin=path)
            rows.append(_manifest_row(payload))
        return tuple(sorted(rows, key=lambda row: row["cache_key"]))

    # -- internal ------------------------------------------------------

    def _read_entry(self, text: str, key: str, *, origin: Any) -> CompiledProblem:
        try:
            document = _load_strict_json(text)
        except ContractError as error:
            raise _origin(error, "", origin) from None
        payload = _validate_envelope(document, key, origin)
        grid = _validate_payload_fields(payload, key, expected_resolver=self._resolver_version, origin=origin)
        return _reconstruct_compiled(payload, grid, origin)
