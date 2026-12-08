"""Pure-data scalar rate expressions with explicit discrete/continuous semantics.

The module deliberately stores only identifiers, numeric values and mappings.  It
never stores callables and never evaluates source expressions.  Exact mass-action
rates use combinatorial counts.  Their optional continuous extension is the
non-negative asymptotic power law ``c / prod(m_i!) * prod(x_i**m_i)``; this is an
explicitly recorded approximation, not the exact combinatorial rate evaluated at
real-valued counts.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, NoReturn

import numpy as np

from ._jsonptr import pointer_token as _pointer_token
from .errors import ContractError, contract_error


_JSON_SCALARS = (str, int, float, bool, type(None))
_SUPPORTED_OPS = frozenset(
    {
        "constant",
        "parameter",
        "state",
        "input",
        "context",
        "time",
        "add",
        "sub",
        "mul",
        "div",
        "neg",
        "pow",
        "exp",
        "log",
        "hill_activate",
        "hill_repress",
        "mass_action",
        "scale",
    }
)
_LEAF_OPS = frozenset({"constant", "parameter", "state", "input", "context", "time"})
_REFERENCE_OPS = frozenset({"parameter", "state", "input", "context"})
_DOMAIN_VALUES = frozenset({"real", "continuous", "nonnegative", "positive", "count"})


def _fail(
    code: str,
    path: str,
    expected: str,
    actual: Any,
    *,
    stage: str = "schema",
    object_ref: str | None = None,
    remedy: str = "",
) -> NoReturn:
    raise contract_error(
        code,
        path,
        expected,
        actual,
        stage=stage,
        object_ref=object_ref,
        blocking_scope="run" if stage == "run" else "model",
        remedy=remedy,
    )


def _identifier(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        _fail("E-SERIAL-001", path, "a non-empty UTF-8 NFC string", value)
    if unicodedata.normalize("NFC", value) != value:
        _fail("E-SERIAL-001", path, "an NFC-normalized identifier", value)
    return value


def _real(value: Any, path: str, *, stage: str = "run") -> float:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _fail("E-NUM-001", path, "a finite real scalar", repr(value), stage=stage)
    result = float(value)
    if not math.isfinite(result):
        _fail("E-NUM-001", path, "a finite real scalar", repr(value), stage=stage)
    return result


def _freeze(value: Any, path: str) -> Any:
    if isinstance(value, FrozenMap):
        return value
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        _fail("E-SERIAL-001", path, "finite JSON numbers", value)
    if isinstance(value, _JSON_SCALARS):
        return value
    if isinstance(value, Mapping):
        return FrozenMap(value, _path=path)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item, f"{path}/{index}") for index, item in enumerate(value))
    _fail(
        "E-SERIAL-001",
        path,
        "JSON-like data composed of mappings, sequences and finite scalars",
        type(value).__name__,
    )


def _thaw(value: Any) -> Any:
    if isinstance(value, FrozenMap):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


class FrozenMap(Mapping[str, Any]):
    """A small recursively immutable, JSON-oriented mapping."""

    __slots__ = ("_data",)

    def __init__(self, values: Mapping[str, Any] | None = None, *, _path: str = "") -> None:
        if values is None:
            values = {}
        if not isinstance(values, Mapping):
            _fail("E-SERIAL-001", _path, "a mapping", type(values).__name__)
        data: dict[str, Any] = {}
        for key, value in values.items():
            if not isinstance(key, str):
                _fail("E-SERIAL-001", _path, "string mapping keys", repr(key))
            data[key] = _freeze(value, f"{_path}/{_pointer_token(key)}")
        object.__setattr__(self, "_data", MappingProxyType(data))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("FrozenMap is immutable")

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"FrozenMap({dict(self._data)!r})"

    def to_dict(self) -> dict[str, Any]:
        return _thaw(self)


@dataclass(frozen=True, slots=True)
class RateNode:
    """One immutable scalar operation in a :class:`RateDAG`.

    ``params`` contains named literal arguments or explicit environment references.
    ``dependencies`` contains only node IDs; state, parameter, input and context
    references never fall back to another environment by name.
    """

    id: str
    op: str
    params: Mapping[str, Any] = field(default_factory=FrozenMap)
    dependencies: tuple[str, ...] = ()
    unit: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        _identifier(self.id, "/id")
        if self.op not in _SUPPORTED_OPS:
            _fail("E-CAP-001", "/op", f"one of {sorted(_SUPPORTED_OPS)}", self.op, object_ref=self.id)
        if isinstance(self.dependencies, str):
            _fail("E-REF-001", "/dependencies", "a sequence of node IDs", self.dependencies, object_ref=self.id)
        dependencies = tuple(self.dependencies)
        for index, dependency in enumerate(dependencies):
            _identifier(dependency, f"/dependencies/{index}")
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "params", _freeze(self.params, "/params"))
        object.__setattr__(self, "metadata", _freeze(self.metadata, "/metadata"))
        if self.unit is not None:
            _identifier(self.unit, "/unit")

        if self.op == "constant":
            _require_arity(self, 0)
            if "value" not in self.params:
                _fail("E-SERIAL-001", "/params/value", "a finite constant", "missing", object_ref=self.id)
            _real(self.params["value"], "/params/value", stage="schema")
        elif self.op in _REFERENCE_OPS:
            _require_arity(self, 0)
            _identifier(self.params.get("name"), "/params/name")
            default_domain = "real" if self.op in {"parameter", "context"} else "continuous"
            domain = self.params.get("domain", default_domain)
            if domain not in _DOMAIN_VALUES:
                _fail("E-STATE-001", "/params/domain", f"one of {sorted(_DOMAIN_VALUES)}", domain, object_ref=self.id)
        elif self.op == "time":
            _require_arity(self, 0)
        elif self.op in {"add", "mul"}:
            _require_min_arity(self, 1)
        elif self.op in {"sub", "div"}:
            _require_arity(self, 2)
        elif self.op in {"neg", "exp", "log", "scale"}:
            _require_arity(self, 1)
            if self.op == "scale":
                if "factor" not in self.params:
                    _fail("E-SERIAL-001", "/params/factor", "a finite numeric scale", "missing", object_ref=self.id)
                _real(self.params["factor"], "/params/factor", stage="schema")
        elif self.op == "pow":
            if len(self.dependencies) == 1:
                if "exponent" not in self.params:
                    _fail("E-SERIAL-001", "/params/exponent", "a constant exponent", "missing", object_ref=self.id)
                _real(self.params["exponent"], "/params/exponent", stage="schema")
            elif len(self.dependencies) == 2:
                # The second node is checked to be constant by RateDAG.
                pass
            else:
                _fail("E-REF-001", "/dependencies", "base only, or base and constant exponent", dependencies, object_ref=self.id)
        elif self.op in {"hill_activate", "hill_repress"}:
            _require_arity(self, 1)
            for name in ("K", "n", "V"):
                if name not in self.params:
                    _fail("E-SERIAL-001", f"/params/{name}", "a finite constant or parameter name", "missing", object_ref=self.id)
                value = self.params[name]
                if not isinstance(value, str):
                    _real(value, f"/params/{name}", stage="schema")
        elif self.op == "mass_action":
            self._normalize_mass_action()

    def _normalize_mass_action(self) -> None:
        params = dict(self.params)
        params.setdefault("form", "combinatorial")
        params.setdefault("continuous_extension", "power_law")
        if params["form"] not in {"combinatorial", "power_law"}:
            _fail("E-APPROX-001", "/params/form", "combinatorial or power_law", params["form"], object_ref=self.id)
        if params["continuous_extension"] != "power_law":
            _fail(
                "E-APPROX-001",
                "/params/continuous_extension",
                "the declared non-negative power_law extension",
                params["continuous_extension"],
                object_ref=self.id,
            )
        reactants = params.get("reactants")
        if not isinstance(reactants, Mapping):
            _fail("E-SERIAL-001", "/params/reactants", "a node-ID to positive-integer mapping", reactants, object_ref=self.id)
        for reactant, multiplicity in reactants.items():
            _identifier(reactant, "/params/reactants")
            if isinstance(multiplicity, bool) or not isinstance(multiplicity, numbers.Integral) or multiplicity <= 0:
                _fail("E-STATE-001", f"/params/reactants/{_pointer_token(reactant)}", "a positive integer", multiplicity, object_ref=self.id)
        if set(reactants) != set(self.dependencies) or len(reactants) != len(self.dependencies):
            _fail("E-REF-001", "/dependencies", "exactly the reactant node IDs, without duplicates", self.dependencies, object_ref=self.id)
        _identifier(params.get("rate_constant"), "/params/rate_constant")
        object.__setattr__(self, "params", FrozenMap(params))
        metadata = dict(self.metadata)
        metadata["rate_constant_semantics"] = (
            "exact_combinatorial" if params["form"] == "combinatorial" else "power_law"
        )
        metadata["continuous_extension"] = "power_law"
        metadata["continuous_constant_rule"] = (
            "c_power = c_combinatorial / product(factorial(multiplicity))"
            if params["form"] == "combinatorial"
            else "c_power is declared independently; no combinatorial conversion is implied"
        )
        object.__setattr__(self, "metadata", FrozenMap(metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "op": self.op,
            "params": _thaw(self.params),
            "dependencies": list(self.dependencies),
            "unit": self.unit,
            "metadata": _thaw(self.metadata),
        }

    @classmethod
    def _from_trusted_record(cls, record: Mapping[str, Any]) -> "RateNode":
        """Build one node from an already-admitted field record.

        This is the single construction path shared by the strict serializer
        (:func:`cytoweave.serialization._decode_node`, whose record has
        already passed the strict tree prechecks) and the deprecated lenient
        ``RateNode.from_dict(..., strict=False)`` escape hatch.  The
        serializer must call this instead of :meth:`from_dict`, otherwise
        strict decoding would recurse; the lenient node reader must call it
        instead of :meth:`from_dict` too, otherwise the escape hatch would
        silently become strict.

        The record is *trusted* only with respect to strict-JSON concerns
        (field whitelist, NFC keys/strings, safe integers, non-finite
        numbers, ``__type__``); those prechecks belong to the caller that
        decides how strict the record must be.  Every :class:`RateNode`
        semantic invariant still runs in ``__post_init__`` and reports paths
        relative to the node root (``/id``, ``/params/...``).
        """

        return cls(
            id=record["id"],
            op=record["op"],
            params=record.get("params", {}),
            dependencies=tuple(record.get("dependencies", ())),
            unit=record.get("unit"),
            metadata=record.get("metadata", {}),
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, strict: bool = True) -> "RateNode":
        """Decode one pure-data node mapping through the shared strict reader.

        The default is strict: the same field whitelist, required-field,
        NFC string/key, JSON-safe integer, finite-float and reflective
        ``__type__`` checks used by the ``RateDAG`` payload reader run here,
        with JSON-Pointer paths relative to this node root (``/typo``,
        ``/params/value``).  A node nested in a DAG therefore reports the
        identical diagnostics prefixed with ``/nodes/<index>``.  Only the
        node itself is validated -- DAG structure (unique IDs, dependencies,
        output) is not invented or resolved.

        ``strict=False`` is a temporary deprecation escape hatch reproducing
        the pre-2026-12 behaviour (unknown fields are dropped and no strict
        scalar checks run).  It must not be used for new payloads.
        """

        if strict:
            # Local import keeps the rates<->serialization dependency acyclic.
            from .serialization import _decode_node, _strict_tree

            return _decode_node(_strict_tree(data, ""), "")
        return cls._from_trusted_record(data)


def _require_arity(node: RateNode, arity: int) -> None:
    if len(node.dependencies) != arity:
        _fail("E-REF-001", "/dependencies", f"exactly {arity} dependencies", node.dependencies, object_ref=node.id)


def _require_min_arity(node: RateNode, arity: int) -> None:
    if len(node.dependencies) < arity:
        _fail("E-REF-001", "/dependencies", f"at least {arity} dependencies", node.dependencies, object_ref=node.id)


@dataclass(frozen=True, slots=True)
class RateDAG:
    """An immutable, validated DAG with one declared output node ID."""

    nodes: tuple[RateNode, ...]
    output: str
    metadata: Mapping[str, Any] = field(default_factory=FrozenMap)
    _node_map: Mapping[str, RateNode] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        nodes = tuple(self.nodes)
        if not nodes:
            _fail("E-REF-001", "/nodes", "at least one node", nodes)
        if any(not isinstance(node, RateNode) for node in nodes):
            _fail("E-SERIAL-001", "/nodes", "only RateNode instances", "invalid node")
        _identifier(self.output, "/output")
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "metadata", _freeze(self.metadata, "/metadata"))
        node_map: dict[str, RateNode] = {}
        for index, node in enumerate(nodes):
            if node.id in node_map:
                _fail("E-REF-001", f"/nodes/{index}/id", "a unique node ID", node.id, object_ref=node.id)
            node_map[node.id] = node
        for node in nodes:
            for dependency in node.dependencies:
                if dependency not in node_map:
                    _fail(
                        "E-REF-001",
                        f"/nodes/{node.id}/dependencies",
                        "only declared node IDs",
                        dependency,
                        object_ref=node.id,
                    )
            if node.op == "pow" and len(node.dependencies) == 2:
                exponent = node_map[node.dependencies[1]]
                if exponent.op != "constant":
                    _fail("E-CAP-001", f"/nodes/{node.id}/dependencies/1", "a constant exponent node", exponent.op, object_ref=node.id)
            if node.op == "mass_action":
                for reactant in node.dependencies:
                    state_node = node_map[reactant]
                    if state_node.op != "state":
                        _fail("E-STATE-001", f"/nodes/{node.id}/params/reactants", "explicit state-node references", state_node.op, object_ref=node.id)
                    domain = state_node.params.get("domain", "continuous")
                    if node.params["form"] == "combinatorial" and domain != "count":
                        _fail("E-STATE-001", f"/nodes/{reactant}/params/domain", "count for exact mass action", domain, object_ref=reactant)
                    if node.params["form"] == "power_law" and domain not in {"count", "nonnegative"}:
                        _fail("E-STATE-001", f"/nodes/{reactant}/params/domain", "count or nonnegative for power-law mass action", domain, object_ref=reactant)
        if self.output not in node_map:
            _fail("E-REF-001", "/output", "a declared node ID", self.output)
        object.__setattr__(self, "_node_map", MappingProxyType(node_map))
        _check_acyclic(node_map)

    @property
    def output_id(self) -> str:
        return self.output

    @property
    def output_node(self) -> RateNode:
        return self._node_map[self.output]

    @property
    def node_ids(self) -> tuple[str, ...]:
        return tuple(node.id for node in self.nodes)

    def node(self, node_id: str) -> RateNode:
        try:
            return self._node_map[node_id]
        except KeyError:
            _fail("E-REF-001", "/node", "a declared node ID", node_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "RateDAG",
            "nodes": [node.to_dict() for node in self.nodes],
            "output": self.output,
            "metadata": _thaw(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RateDAG":
        """Decode a pure-data DAG mapping through the shared strict validator.

        ``from_dict`` and :meth:`from_json` share one strict payload
        validator (:mod:`cytoweave.serialization`): unknown DAG/node fields,
        non-NFC strings and keys, integers outside the JSON safe range,
        non-finite floats and reflective ``__type__`` keys are rejected with
        the same error code and JSON-Pointer path as the text entry points,
        instead of being silently dropped.  Records emitted by
        :meth:`to_dict` (including the legacy optional ``kind`` field and
        tuples in place of JSON arrays) still round-trip.

        The former lenient ``strict=False`` mapping reader has been retired:
        every mapping is validated strictly, and passing a ``strict``
        keyword is a :class:`TypeError`.
        """

        # Local import keeps the rates<->serialization dependency acyclic.
        from .serialization import decode_rate_dag_payload

        return decode_rate_dag_payload(data)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> "RateDAG":
        """Decode legacy bare DAG text through the shared strict reader.

        Backward compatible for valid bare records emitted by
        :meth:`to_json`; duplicate keys, ``NaN``/``Infinity``, unknown
        fields, non-NFC strings and unsafe integers now raise
        :class:`ContractError` instead of being silently accepted or
        dropped.  The v1 exchange envelope lives in
        :mod:`cytoweave.serialization`.
        """

        # Local import keeps the rates<->serialization dependency acyclic.
        from .serialization import decode_rate_dag_text

        return decode_rate_dag_text(text)

    @property
    def digest(self) -> str:
        encoded = self.to_json().encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def _check_acyclic(node_map: Mapping[str, RateNode]) -> None:
    colors: dict[str, int] = {}
    for root in node_map:
        if colors.get(root, 0) == 2:
            continue
        stack: list[tuple[str, int]] = [(root, 0)]
        while stack:
            node_id, dependency_index = stack[-1]
            color = colors.get(node_id, 0)
            if color == 2:
                stack.pop()
                continue
            colors[node_id] = 1
            dependencies = node_map[node_id].dependencies
            if dependency_index < len(dependencies):
                stack[-1] = (node_id, dependency_index + 1)
                dependency = dependencies[dependency_index]
                dependency_color = colors.get(dependency, 0)
                if dependency_color == 1:
                    _fail("E-REF-001", "/nodes", "an acyclic graph", f"cycle through {dependency}", object_ref=node_id)
                if dependency_color == 0:
                    stack.append((dependency, 0))
            else:
                colors[node_id] = 2
                stack.pop()


@dataclass(frozen=True, slots=True)
class _Dual:
    value: float
    derivatives: np.ndarray


@dataclass(frozen=True, slots=True)
class _Environment:
    state: Mapping[str, Any]
    parameters: Mapping[str, Any]
    inputs: Mapping[str, Any] | None
    context: Mapping[str, Any] | None
    time: float
    continuous: bool


def _zeros(size: int) -> np.ndarray:
    return np.zeros(size, dtype=float)


def _dual(value: Any, size: int) -> _Dual:
    return _Dual(_real(value, "/value"), _zeros(size))


def _lookup(environment: Mapping[str, Any] | None, name: str, kind: str) -> Any:
    if environment is None or name not in environment:
        _fail("E-REF-001", f"/{kind}/{_pointer_token(name)}", f"an explicitly bound {kind} reference", "missing", stage="run", object_ref=name)
    return environment[name]


def _reference_derivative(kind: str, name: str, variable_indices: Mapping[str, int], size: int) -> np.ndarray:
    derivatives = _zeros(size)
    index = variable_indices.get(f"{kind}:{name}")
    if index is not None:
        derivatives[index] = 1.0
    return derivatives


def _domain_value(raw: Any, domain: str, path: str, continuous: bool) -> float:
    value = _real(raw, path)
    if domain == "count":
        if value < 0:
            _fail("E-STATE-001", path, "a non-negative count", raw)
        if not continuous and not value.is_integer():
            _fail("E-STATE-001", path, "a non-negative integer count (or explicit continuous=True)", raw)
    elif domain == "nonnegative" and value < 0:
        _fail("E-STATE-001", path, "a non-negative real", raw)
    elif domain == "positive" and value <= 0:
        _fail("E-STATE-001", path, "a positive real", raw)
    return value


def _leaf_dual(
    node: RateNode,
    env: _Environment,
    variable_indices: Mapping[str, int],
    size: int,
) -> _Dual:
    op = node.op
    if op == "constant":
        return _Dual(_real(node.params["value"], f"/nodes/{node.id}/params/value"), _zeros(size))
    if op == "time":
        return _Dual(env.time, _zeros(size))
    name = node.params["name"]
    if op == "state":
        raw = _lookup(env.state, name, "state")
        default_domain = "continuous"
    elif op == "parameter":
        raw = _lookup(env.parameters, name, "parameters")
        default_domain = "real"
    elif op == "input":
        raw = _lookup(env.inputs, name, "inputs")
        default_domain = "continuous"
    elif op == "context":
        raw = _lookup(env.context, name, "context")
        default_domain = "real"
    else:
        raise AssertionError(f"unexpected leaf op {op}")
    domain = node.params.get("domain", default_domain)
    value = _domain_value(raw, domain, f"/{op}/{_pointer_token(name)}", env.continuous)
    return _Dual(value, _reference_derivative(op, name, variable_indices, size))


def _named_or_constant(
    value: Any,
    env: _Environment,
    variable_indices: Mapping[str, int],
    size: int,
    path: str,
) -> _Dual:
    if isinstance(value, str):
        name = _identifier(value, path)
        raw = _lookup(env.parameters, name, "parameters")
        return _Dual(_real(raw, f"/parameters/{_pointer_token(name)}"), _reference_derivative("parameter", name, variable_indices, size))
    return _Dual(_real(value, path), _zeros(size))


def _multiply(left: _Dual, right: _Dual) -> _Dual:
    return _Dual(left.value * right.value, left.derivatives * right.value + right.derivatives * left.value)


def _power_constant(base: _Dual, exponent: float, path: str) -> _Dual:
    x = base.value
    if x < 0 and not exponent.is_integer():
        _fail("E-NUM-001", path, "a non-negative base for a non-integer exponent", x)
    if x == 0 and exponent <= 0:
        _fail("E-NUM-001", path, "undefined 0**0 and negative powers of zero are rejected", exponent)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        value = float(np.power(x, exponent))
    if exponent == 0:
        derivatives = _zeros(len(base.derivatives))
    elif x == 0:
        if exponent == 1:
            derivatives = base.derivatives.copy()
        elif exponent > 1:
            derivatives = _zeros(len(base.derivatives))
        else:
            _fail("E-NUM-001", path, "a finite derivative at zero", exponent)
    else:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            derivatives = exponent * float(np.power(x, exponent - 1.0)) * base.derivatives
    return _Dual(value, derivatives)


def _hill_scalar_parts(x: float, K: float, n: float, V: float, activation: bool) -> tuple[float, float, float, float]:
    """Return value, activation fraction, repression fraction and q=r/(1+r)^2."""
    if x == 0:
        activate = 0.0
        repress = 1.0
        q = 0.0
    elif x <= K:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            ratio = float(np.power(x / K, n))
        activate = ratio / (1.0 + ratio)
        repress = 1.0 / (1.0 + ratio)
        q = ratio / (1.0 + ratio) ** 2
    else:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            inverse = float(np.power(K / x, n))
        activate = 1.0 / (1.0 + inverse)
        repress = inverse / (1.0 + inverse)
        q = inverse / (1.0 + inverse) ** 2
    return (V * activate if activation else V * repress), activate, repress, q


def _validate_hill(x: float, K: float, n: float, V: float, path: str) -> None:
    if x < 0:
        _fail("E-STATE-001", f"{path}/x", "x >= 0", x)
    if K <= 0:
        _fail("E-STATE-001", f"{path}/K", "K > 0", K)
    if V < 0:
        _fail("E-STATE-001", f"{path}/V", "V >= 0", V)
    if n <= 0:
        _fail("E-STATE-001", f"{path}/n", "n > 0", n)


def _hill_dual(x: _Dual, K: _Dual, n: _Dual, V: _Dual, activation: bool, path: str) -> _Dual:
    _validate_hill(x.value, K.value, n.value, V.value, path)
    value, activate, repress, q = _hill_scalar_parts(x.value, K.value, n.value, V.value, activation)
    fraction = activate if activation else repress
    sign = 1.0 if activation else -1.0
    derivatives = fraction * V.derivatives
    if x.value == 0:
        if V.value != 0 and n.value < 1 and np.any(x.derivatives != 0):
            _fail("E-NUM-001", path, "a finite Hill derivative at x=0 requires n >= 1", n.value)
        if n.value == 1:
            derivatives = derivatives + sign * V.value / K.value * x.derivatives
        # All derivatives with respect to K and n have limit zero at x=0.
        return _Dual(value, derivatives)
    log_ratio = math.log(x.value) - math.log(K.value)
    d_log_ratio = (
        n.value / x.value * x.derivatives
        - n.value / K.value * K.derivatives
        + log_ratio * n.derivatives
    )
    derivatives = derivatives + sign * V.value * q * d_log_ratio
    return _Dual(value, derivatives)


def _mass_action_dual(
    node: RateNode,
    dependencies: Sequence[_Dual],
    env: _Environment,
    variable_indices: Mapping[str, int],
    size: int,
) -> _Dual:
    path = f"/nodes/{node.id}"
    constant = _named_or_constant(node.params["rate_constant"], env, variable_indices, size, f"{path}/params/rate_constant")
    if constant.value < 0:
        _fail("E-STATE-001", f"{path}/params/rate_constant", "a non-negative reaction constant", constant.value)
    form = node.params["form"]
    if form == "power_law" and not env.continuous:
        _fail("E-APPROX-001", path, "continuous=True for a declared power_law rate", "discrete evaluation")
    if form == "combinatorial" and not env.continuous:
        value = constant.value
        for index, dependency in enumerate(dependencies):
            count = dependency.value
            if count < 0 or not count.is_integer():
                _fail("E-STATE-001", path, "non-negative integer reactant counts", count)
            multiplicity = int(node.params["reactants"][node.dependencies[index]])
            value *= math.comb(int(count), multiplicity)
        return _Dual(value, _zeros(size))

    # Explicit non-negative continuous power law.  For a combinatorial source,
    # c/factorial is the asymptotic power-law constant, not a reused power-law c.
    result = constant
    for index, dependency in enumerate(dependencies):
        if dependency.value < 0:
            _fail("E-STATE-001", path, "non-negative continuous reactants", dependency.value)
        multiplicity = int(node.params["reactants"][node.dependencies[index]])
        factor = _power_constant(dependency, float(multiplicity), path)
        if form == "combinatorial":
            divisor = math.factorial(multiplicity)
            factor = _Dual(factor.value / divisor, factor.derivatives / divisor)
        result = _multiply(result, factor)
    return result


def _check_dual(dual: _Dual, node: RateNode) -> _Dual:
    if not math.isfinite(dual.value) or not np.all(np.isfinite(dual.derivatives)):
        _fail("E-NUM-001", f"/nodes/{node.id}", "a finite scalar and finite requested derivatives", repr(dual.value), object_ref=node.id)
    return dual


def _node_dual(
    node_id: str,
    dag: RateDAG,
    env: _Environment,
    variable_indices: Mapping[str, int],
    memo: dict[str, _Dual],
) -> _Dual:
    if node_id in memo:
        return memo[node_id]
    node = dag._node_map[node_id]
    # Variable indices are contiguous and cover the full declared order.
    size = max(variable_indices.values(), default=-1) + 1
    if node.op in _LEAF_OPS:
        result = _leaf_dual(node, env, variable_indices, size)
    else:
        dependencies = [_node_dual(dependency, dag, env, variable_indices, memo) for dependency in node.dependencies]
        path = f"/nodes/{node_id}"
        if node.op == "add":
            result = _Dual(sum(item.value for item in dependencies), sum((item.derivatives for item in dependencies), _zeros(size)))
        elif node.op == "mul":
            result = _Dual(1.0, _zeros(size))
            for dependency in dependencies:
                result = _multiply(result, dependency)
        elif node.op == "sub":
            result = _Dual(dependencies[0].value - dependencies[1].value, dependencies[0].derivatives - dependencies[1].derivatives)
        elif node.op == "div":
            denominator = dependencies[1].value
            if denominator == 0:
                _fail("E-NUM-001", path, "a non-zero divisor", denominator, object_ref=node_id)
            left, right = dependencies
            result = _Dual(left.value / right.value, (left.derivatives * right.value - right.derivatives * left.value) / right.value**2)
        elif node.op == "neg":
            result = _Dual(-dependencies[0].value, -dependencies[0].derivatives)
        elif node.op == "pow":
            if len(node.dependencies) == 1:
                exponent = _real(node.params["exponent"], f"{path}/params/exponent")
            else:
                exponent = dependencies[1].value
            result = _power_constant(dependencies[0], exponent, path)
        elif node.op == "exp":
            with np.errstate(over="ignore", invalid="ignore"):
                value = float(np.exp(dependencies[0].value))
            result = _Dual(value, value * dependencies[0].derivatives)
        elif node.op == "log":
            if dependencies[0].value <= 0:
                _fail("E-NUM-001", path, "a positive logarithm argument", dependencies[0].value, object_ref=node_id)
            result = _Dual(math.log(dependencies[0].value), dependencies[0].derivatives / dependencies[0].value)
        elif node.op == "scale":
            factor = _real(node.params["factor"], f"{path}/params/factor")
            result = _Dual(factor * dependencies[0].value, factor * dependencies[0].derivatives)
        elif node.op in {"hill_activate", "hill_repress"}:
            K = _named_or_constant(node.params["K"], env, variable_indices, size, f"{path}/params/K")
            n = _named_or_constant(node.params["n"], env, variable_indices, size, f"{path}/params/n")
            V = _named_or_constant(node.params["V"], env, variable_indices, size, f"{path}/params/V")
            result = _hill_dual(dependencies[0], K, n, V, node.op == "hill_activate", path)
        elif node.op == "mass_action":
            result = _mass_action_dual(node, dependencies, env, variable_indices, size)
        else:
            raise AssertionError(f"unsupported op {node.op}")
    result = _check_dual(result, node)
    memo[node_id] = result
    return result


def _declared_variables(dag: RateDAG) -> dict[str, set[str]]:
    declared: dict[str, set[str]] = {"state": set(), "parameter": set(), "input": set()}
    for node in dag.nodes:
        if node.op in declared:
            declared[node.op].add(node.params["name"])
        if node.op in {"hill_activate", "hill_repress"}:
            for key in ("K", "n", "V"):
                value = node.params[key]
                if isinstance(value, str):
                    declared["parameter"].add(value)
        if node.op == "mass_action":
            declared["parameter"].add(node.params["rate_constant"])
    return declared


def _resolve_variable_order(dag: RateDAG, variable_order: Sequence[str]) -> dict[str, int]:
    if isinstance(variable_order, str):
        _fail("E-REF-001", "/variable_order", "a sequence of unique variable references", variable_order)
    declared = _declared_variables(dag)
    resolved: dict[str, int] = {}
    for index, variable in enumerate(variable_order):
        _identifier(variable, f"/variable_order/{index}")
        if ":" in variable:
            kind, name = variable.split(":", 1)
            if kind not in declared or name not in declared[kind]:
                _fail("E-REF-001", f"/variable_order/{index}", "a declared state:, parameter: or input: reference", variable)
            key = variable
        else:
            matches = [kind for kind, names in declared.items() if variable in names]
            if len(matches) != 1:
                _fail("E-REF-001", f"/variable_order/{index}", "an unambiguous declared variable; use kind:name", variable)
            key = f"{matches[0]}:{variable}"
        if key in resolved:
            _fail("E-REF-001", f"/variable_order/{index}", "unique variables", variable)
        resolved[key] = index
    return resolved


def evaluate(
    dag: RateDAG,
    state: Mapping[str, Any],
    parameters: Mapping[str, Any],
    *,
    time: Any = 0,
    inputs: Mapping[str, Any] | None = None,
    context: Mapping[str, Any] | None = None,
    continuous: bool = False,
) -> float:
    """Evaluate the unique output and return a finite Python float.

    References are resolved only in their declared environment.  ``continuous``
    explicitly selects the recorded continuous extension of count-domain nodes.
    """

    if not isinstance(dag, RateDAG):
        _fail("E-SERIAL-001", "/dag", "a RateDAG", type(dag).__name__)
    time_value = _real(time, "/time")
    env = _Environment(state, parameters, inputs, context, time_value, bool(continuous))
    result = _node_dual(dag.output, dag, env, {}, {})
    return float(result.value)


def jacobian(
    dag: RateDAG,
    state: Mapping[str, Any],
    parameters: Mapping[str, Any],
    variable_order: Sequence[str],
    *,
    time: Any = 0,
    inputs: Mapping[str, Any] | None = None,
    context: Mapping[str, Any] | None = None,
    continuous: bool = False,
) -> np.ndarray:
    """Return analytic partial derivatives in exactly ``variable_order`` order.

    Bare names are accepted only when unique across state/parameter/input
    declarations; ``state:x``, ``parameter:c`` and ``input:u`` are always valid.
    Exact discrete mass action is rejected unless ``continuous=True`` selects its
    declared power-law extension.  No finite differences are used here.
    """

    if not isinstance(dag, RateDAG):
        _fail("E-SERIAL-001", "/dag", "a RateDAG", type(dag).__name__)
    if not continuous:
        for node in dag.nodes:
            if node.op == "mass_action":
                _fail(
                    "E-APPROX-001",
                    f"/nodes/{node.id}",
                    "continuous=True and a declared continuous extension before differentiation",
                    "discrete mass action",
                    object_ref=node.id,
                    remedy="Use exact discrete events or explicitly select continuous=True.",
                )
    variable_indices = _resolve_variable_order(dag, variable_order)
    if not continuous:
        for reference in variable_indices:
            kind, name = reference.split(":", 1)
            for node in dag.nodes:
                if (
                    node.op == kind
                    and node.params.get("name") == name
                    and node.params.get("domain") == "count"
                ):
                    _fail(
                        "E-APPROX-001",
                        "/variable_order",
                        "continuous=True before differentiating a count-domain variable",
                        reference,
                        object_ref=node.id,
                    )
    time_value = _real(time, "/time")
    env = _Environment(state, parameters, inputs, context, time_value, bool(continuous))
    result = _node_dual(dag.output, dag, env, variable_indices, {})
    return np.asarray(result.derivatives, dtype=float)


def _hill_math(x: Any, K: Any, n: Any, V: Any, activation: bool) -> float:
    x_value = _real(x, "/x")
    K_value = _real(K, "/K")
    n_value = _real(n, "/n")
    V_value = _real(V, "/V")
    _validate_hill(x_value, K_value, n_value, V_value, "")
    value = _hill_scalar_parts(x_value, K_value, n_value, V_value, activation)[0]
    if not math.isfinite(value):
        _fail("E-NUM-001", "/result", "a finite Hill value", value)
    return float(value)


def hill_activate(x: Any, K: Any, n: Any, V: Any) -> float:
    """Return ``V*x**n/(K**n+x**n)`` with a stable denominator."""

    return _hill_math(x, K, n, V, True)


def hill_repress(x: Any, K: Any, n: Any, V: Any) -> float:
    """Return ``V*K**n/(K**n+x**n)`` with a stable denominator."""

    return _hill_math(x, K, n, V, False)


def michaelis_menten(x: Any, K: Any, V: Any) -> float:
    """Return the Hill coefficient-one kernel ``V*x/(K+x)``."""

    return _hill_math(x, K, 1.0, V, True)


def constant(node_id: str, value: Any, *, unit: str | None = "1", metadata: Mapping[str, Any] | None = None) -> RateNode:
    return RateNode(node_id, "constant", {"value": value}, unit=unit, metadata=metadata or {})


def parameter(
    node_id: str,
    name: str | None = None,
    *,
    domain: str = "real",
    unit: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> RateNode:
    return RateNode(node_id, "parameter", {"name": name or node_id, "domain": domain}, unit=unit, metadata=metadata or {})


def state(
    node_id: str,
    name: str | None = None,
    *,
    domain: str = "continuous",
    unit: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> RateNode:
    return RateNode(node_id, "state", {"name": name or node_id, "domain": domain}, unit=unit, metadata=metadata or {})


def input(
    node_id: str,
    name: str | None = None,
    *,
    domain: str = "continuous",
    unit: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> RateNode:
    return RateNode(node_id, "input", {"name": name or node_id, "domain": domain}, unit=unit, metadata=metadata or {})


def context(node_id: str, name: str | None = None, *, unit: str | None = None) -> RateNode:
    return RateNode(node_id, "context", {"name": name or node_id, "domain": "real"}, unit=unit)


def add(node_id: str, *dependencies: str, unit: str | None = None) -> RateNode:
    return RateNode(node_id, "add", dependencies=tuple(dependencies), unit=unit)


def sub(node_id: str, left: str, right: str, *, unit: str | None = None) -> RateNode:
    return RateNode(node_id, "sub", dependencies=(left, right), unit=unit)


def mul(node_id: str, *dependencies: str, unit: str | None = None) -> RateNode:
    return RateNode(node_id, "mul", dependencies=tuple(dependencies), unit=unit)


def div(node_id: str, numerator: str, denominator: str, *, unit: str | None = None) -> RateNode:
    return RateNode(node_id, "div", dependencies=(numerator, denominator), unit=unit)


def neg(node_id: str, dependency: str, *, unit: str | None = None) -> RateNode:
    return RateNode(node_id, "neg", dependencies=(dependency,), unit=unit)


def pow(node_id: str, base: str, exponent: Any, *, unit: str | None = None) -> RateNode:
    return RateNode(node_id, "pow", {"exponent": exponent}, (base,), unit)


def exp(node_id: str, dependency: str, *, unit: str | None = "1") -> RateNode:
    return RateNode(node_id, "exp", dependencies=(dependency,), unit=unit)


def log(node_id: str, dependency: str, *, unit: str | None = "1") -> RateNode:
    return RateNode(node_id, "log", dependencies=(dependency,), unit=unit)


def scale(node_id: str, dependency: str, factor: Any, *, unit: str | None = None) -> RateNode:
    return RateNode(node_id, "scale", {"factor": factor}, (dependency,), unit)


def hill_activate_node(node_id: str, dependency: str, K: Any, n: Any, V: Any, *, unit: str | None = None) -> RateNode:
    return RateNode(node_id, "hill_activate", {"K": K, "n": n, "V": V}, (dependency,), unit)


def hill_repress_node(node_id: str, dependency: str, K: Any, n: Any, V: Any, *, unit: str | None = None) -> RateNode:
    return RateNode(node_id, "hill_repress", {"K": K, "n": n, "V": V}, (dependency,), unit)


def michaelis_menten_node(node_id: str, dependency: str, K: Any, V: Any, *, unit: str | None = None) -> RateNode:
    return hill_activate_node(node_id, dependency, K, 1.0, V, unit=unit)


def mass_action_node(
    node_id: str,
    reactants: Mapping[str, int],
    rate_constant: str,
    *,
    form: str = "combinatorial",
    continuous_extension: str = "power_law",
    unit: str | None = "1/time",
    metadata: Mapping[str, Any] | None = None,
) -> RateNode:
    """Construct a mass-action node; reactant keys are explicit state-node IDs."""

    return RateNode(
        node_id,
        "mass_action",
        {
            "reactants": dict(reactants),
            "rate_constant": rate_constant,
            "form": form,
            "continuous_extension": continuous_extension,
        },
        dependencies=tuple(reactants),
        unit=unit,
        metadata=metadata or {},
    )


def mass_action(
    node_id: str,
    reactants: Mapping[str, int],
    rate_constant: str,
    *,
    form: str = "combinatorial",
    continuous_extension: str = "power_law",
    unit: str | None = "1/time",
    metadata: Mapping[str, Any] | None = None,
) -> RateDAG:
    """Construct a complete DAG from state names, multiplicities and a parameter.

    Exact mode creates explicit ``domain=count`` state leaves.  Declared power-law
    mode creates non-negative continuous leaves and requires ``continuous=True``
    at evaluation.  In exact mode, ``continuous=True`` selects the recorded
    asymptotic power law with constant ``c/prod(m!)``.
    """

    state_domain = "count" if form == "combinatorial" else "nonnegative"
    leaves = [state(reactant, domain=state_domain, unit="1" if form == "combinatorial" else None) for reactant in reactants]
    output = mass_action_node(
        node_id,
        reactants,
        rate_constant,
        form=form,
        continuous_extension=continuous_extension,
        unit=unit,
        metadata=metadata,
    )
    return RateDAG(tuple(leaves) + (output,), node_id)


def scale_rate_law(rate_dag: RateDAG, omega: Any, parameter_map: Mapping[str, str]) -> RateDAG:
    """Return a volume-scaled exact/power-law mass-action DAG.

    This first implementation intentionally supports a DAG whose output is one
    mass-action node and whose other nodes are its state leaves.  ``parameter_map``
    maps the old reaction-constant name to a distinct or identical explicit new
    binding name.  The caller binds ``c_new = c_old * omega**(1-m)``; the factor
    and this relation are recorded, rather than silently rewriting numeric data.
    Arbitrary arithmetic and Hill parameter scaling are rejected explicitly.
    """

    volume = _real(omega, "/omega", stage="schema")
    if volume <= 0:
        _fail("E-STATE-001", "/omega", "omega > 0", omega, stage="schema")
    if not isinstance(rate_dag, RateDAG):
        _fail("E-SERIAL-001", "/rate_dag", "a RateDAG", type(rate_dag).__name__, stage="schema")
    output = rate_dag.output_node
    if output.op != "mass_action" or any(node.op != "state" for node in rate_dag.nodes if node.id != output.id):
        _fail(
            "E-CAP-001",
            "/rate_dag",
            "one mass-action output with explicit state leaves; other scaling is not implemented",
            output.op,
            stage="schema",
            object_ref=output.id,
        )
    if not isinstance(parameter_map, Mapping) or any(not isinstance(key, str) or not isinstance(value, str) for key, value in parameter_map.items()):
        _fail("E-REF-001", "/parameter_map", "an explicit old-name to new-name string mapping", repr(parameter_map), stage="schema")
    old_name = output.params["rate_constant"]
    if set(parameter_map) != {old_name}:
        _fail("E-REF-001", "/parameter_map", f"exactly the mapping for {old_name}", repr(parameter_map), stage="schema")
    new_name = _identifier(parameter_map[old_name], f"/parameter_map/{_pointer_token(old_name)}")
    order = sum(int(multiplicity) for multiplicity in output.params["reactants"].values())
    exponent = 1 - order
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        factor = float(np.power(volume, float(exponent)))
    if not math.isfinite(factor) or factor <= 0:
        _fail("E-NUM-001", "/omega", "a finite positive volume-scaling factor", factor, stage="schema")
    record = {
        "omega": volume,
        "reaction_order": order,
        "exponent": exponent,
        "factor": factor,
        "source_parameter": old_name,
        "scaled_parameter": new_name,
        "relation": "scaled_parameter = source_parameter * omega**(1-reaction_order)",
        "rate_constant_semantics": output.metadata["rate_constant_semantics"],
        "continuous_extension": output.params["continuous_extension"],
        "continuous_constant_rule": output.metadata["continuous_constant_rule"],
    }
    output_params = output.params.to_dict()
    output_params["rate_constant"] = new_name
    output_metadata = output.metadata.to_dict()
    output_metadata["volume_scaling"] = record
    scaled_output = RateNode(
        output.id,
        output.op,
        output_params,
        output.dependencies,
        output.unit,
        output_metadata,
    )
    nodes = tuple(scaled_output if node.id == output.id else node for node in rate_dag.nodes)
    metadata = rate_dag.metadata.to_dict()
    metadata["parent_digest"] = rate_dag.digest
    metadata["volume_scaling"] = record
    metadata["rate_parameter_map"] = {old_name: new_name}
    return RateDAG(nodes, rate_dag.output, metadata)


__all__ = [
    "ContractError",
    "FrozenMap",
    "RateDAG",
    "RateNode",
    "add",
    "constant",
    "context",
    "div",
    "evaluate",
    "exp",
    "hill_activate",
    "hill_activate_node",
    "hill_repress",
    "hill_repress_node",
    "input",
    "jacobian",
    "log",
    "mass_action",
    "mass_action_node",
    "michaelis_menten",
    "michaelis_menten_node",
    "mul",
    "neg",
    "parameter",
    "pow",
    "scale",
    "scale_rate_law",
    "state",
    "sub",
]
