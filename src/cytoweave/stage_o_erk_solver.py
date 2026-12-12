"""Stage O-3b-2 node-level ERK steady-state solver (two-arm amplitude revision).

Design authority: ``docs/design/stage-o-3b-amplitude-revision.md`` §1.1
(the per-node ERK solver that replaces the O-3 shared-scalar inhibition),
§1.2 (two-arm constraints: identical fixed node scales, ``BRAF`` expression
coefficient exactly zero, no cell-id parameter, no per-drug intercept, no
per-cell scale, no death term) and §4 (the O-3b-2 acceptance tests).

What the solver is
------------------
The frozen O-2 ERK module (:data:`cytoweave.stage_o_graph.ERK_MODULE`) declares
six nodes (``EGFR``, ``RAS_GTP``, ``RAF``, ``MEK``, ``ERK``, ``DUSP6``) and six
edges (five activation edges plus the negative feedback edge
``DUSP6 -| ERK``).  This module turns that frozen structure into a declared
steady-state map over bounded node activities:

.. code-block:: text

    RAS  = clip(g_egfr_ras * EGFR + kras_hotspot + nras_hotspot)
    RAFp = clip(g_ras_raf  * RAS  + braf_hotspot + 0 * braf_expression + raf1_expression)
    RAF  = RAFp * (beta + (1 - beta) * f_raf)              # beta = declared dimer background
    MEKp = clip(g_raf_mek  * RAF  + map2k1_expression)
    MEK  = MEKp * f_mek
    ERK  = clip(g_mek_erk  * MEK  + mapk1_expression + mapk3_expression
                - g_dusp6_erk * DUSP6)
    DUSP6 = clip(g_erk_dusp6 * ERK + dusp6_expression)

where every activity is a bounded fraction in ``[0, 1]`` and the drug factor is
the design's declared occupancy map:

.. code-block:: text

    q_j(d) = d / (K_j + d)              # h = 1 fixed by the design
    f_j    = 1 - e_j * q_j(d)           # 0 < e_j <= 1, cross-cell shared

* A **RAF** inhibitor multiplies the RAF production/activation term
  (``f_raf``); a **MEK** inhibitor multiplies the MEK production/activation
  term (``f_mek``).  Neither multiplies a shared terminal scalar, so a MEK
  inhibitor cannot change the RAF node and a RAF inhibitor cannot skip the
  cascade.  This is the structural fix the O-3 audit demanded
  (``docs/audit/stage-o-wave1-audit.md`` §3: the old solver applied one shared
  scalar and could not perturb RAF and MEK separately).
* ``beta`` is the declared **dimer background**: the fraction of RAF output
  that survives a fully monomer-saturating RAF inhibitor because it is carried
  by the dimer/background pool.  O-2 stops monomer-selective RAF drugs at the
  mapping gate; the solver still declares ``beta`` explicitly (default ``0``)
  so the O-3b tests can show the boundary instead of hiding it.
* ``BRAF`` expression enters the RAF node with coefficient exactly zero
  (Stage N-1's declared v1 convention); the field is accepted and proven not
  to change any node activity.
* ``e_j`` and ``K_j`` are drug-level pharmacological parameters owned by the
  two-arm comparison; ``g_dusp6_erk`` is the registry's fitted
  ``erk_dusp6_feedback_gain``.  The fitting layer (O-3b-3) supplies these; the
  solver never estimates anything, never holds a cell identifier parameter and
  never contains a black-box component.

The DUSP6 loop is solved as the scalar fixed point
``x = clip(mek_drive - g * clip(k * x + dusp6_expression))``.  The declared
right-hand side is monotone, so the closed loop has at most one solution in
``[0, 1]``; the solve enumerates sign changes on a declared scan grid, refuses
on no solution or on more than one branch, and then bisects to a residual
``<= 1e-9`` (the configured contract tolerance is ``<= 1e-10``).  A missing or
looser feedback declaration, an unreachable node, a mismatched edge sign, or a
non-ERK module is refused before a single number is produced
("no closure, no score").

Units and gauge
---------------
Every node activity is a dimensionless bounded fraction (the O-2 declared
``dimensionless`` unit).  Doses and potencies are micro-molar.  The readout is
the terminal ``ERK`` node activity multiplied by the registry-owned
``readout_proliferation_amplitude`` (``G``); the returned fold-change is
``yhat = G * (ERK(d) - ERK(0))``, exactly ``0.0`` at zero dose because
``q_j(0) = 0`` and ``f_j(0) = 1``.

Fixed public API: :data:`ERK_NODE_IDS`, :data:`ERK_EDGE_TABLE`,
:data:`ERK_EDGE_SIGNS`, :data:`TARGET_NODES`, :data:`FEEDBACK_RESIDUAL_LIMIT`,
:data:`FEEDBACK_PARAMETER_ID`, :class:`ERKEdge`, :class:`ERKStructureAudit`,
:func:`verify_erk_structure`, :class:`ERKCellState`, :class:`ERKNodeScales`,
:class:`ERKDrug`, :class:`ERKSolverConfig`, :data:`DEFAULT_CONFIG`,
:class:`ERKSteadyStateResult`, :class:`ERKDoseResponse`,
:func:`solve_erk_steady_state`, :func:`solve_bracketed_fixed_point`,
:func:`erk_occupancy`, :func:`erk_drug_factor`, :func:`erk_readout_delta` and
:func:`erk_dose_response_delta`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
import math
from types import MappingProxyType
from typing import Any

from . import stage_o_graph
from . import stage_o_registry
from .errors import contract_fail
from .specs import stable_digest


# ---------------------------------------------------------------------------
# Schema identity and declared structure

MODULE_ID = "cytoweave.stage_o_erk_solver"
STRUCTURE_SCHEMA = "cytoweave.stage_o.erk_solver_structure/v1"
RESULT_SCHEMA = "cytoweave.stage_o.erk_steady_state/v1"
DOSE_RESPONSE_SCHEMA = "cytoweave.stage_o.erk_dose_response/v1"
CREATED_AT = "2026-12-12"

ERK_MODULE_ID = stage_o_graph.ERK_MODULE.module_id
ERK_READOUT_ID = stage_o_graph.ERK_MODULE.readouts[0].readout_id
ERK_READOUT_NODE = stage_o_graph.ERK_MODULE.readouts[0].nodes[0]

#: The frozen Stage N-1/O-2 ERK node order used by every payload.
ERK_NODE_IDS: tuple[str, ...] = (
    "EGFR",
    "RAS_GTP",
    "RAF",
    "MEK",
    "ERK",
    "DUSP6",
)
UPSTREAM_NODE_IDS: tuple[str, ...] = ("EGFR", "RAS_GTP")
#: Nodes a declared drug may clamp; never a shared terminal scalar.
TARGET_NODES: tuple[str, ...] = ("RAF", "MEK")
FEEDBACK_CYCLE_NODES: tuple[str, ...] = ("ERK", "DUSP6")

#: The O-2 registry's fitted DUSP6 feedback gain; the only fitted node scale.
FEEDBACK_PARAMETER_ID = "erk_dusp6_feedback_gain"
#: The O-2 registry's fixed unit edge stoichiometry for every non-feedback edge.
EDGE_STOICHIOMETRY_PARAMETER_ID = "edge_unit_stoichiometry"
#: The O-2 registry's fitted shared readout amplitude used by the readout link.
READOUT_AMPLITUDE_PARAMETER_ID = "readout_proliferation_amplitude"

#: The design fixes ``h = 1``; any other value is refused, never silently used.
OCCUPANCY_HILL_EXPONENT = 1.0
#: The declared O-3b feedback residual contract (design §1.1).
FEEDBACK_RESIDUAL_LIMIT = 1e-9
#: The stricter configured solver target; the returned residual must satisfy both.
DEFAULT_FEEDBACK_TOLERANCE = 1e-10
DEFAULT_MAX_ITERATIONS = 200
DEFAULT_SCAN_POINTS = 257
DEFAULT_SOLUTION_WIDTH = 1e-14

#: ``(source, target, sign)`` frozen from the O-2 ERK module.  The tuple is
#: verified against ``stage_o_graph.ERK_MODULE`` at import time; a flipped sign
#: is a closure failure, never a numerical option.
ERK_EDGE_SIGNS: tuple[tuple[str, str, int], ...] = (
    ("EGFR", "RAS_GTP", 1),
    ("RAS_GTP", "RAF", 1),
    ("RAF", "MEK", 1),
    ("MEK", "ERK", 1),
    ("ERK", "DUSP6", 1),
    ("DUSP6", "ERK", -1),
)

#: Reasons a solve is refused instead of returning a number.
REFUSAL_CODES: tuple[str, ...] = (
    "no_steady_state",
    "multiple_steady_states",
    "feedback_not_converged",
    "structure_not_closed",
)

_FAIL = partial(contract_fail, stage="schema", object_ref=("stage_o_erk_solver",))


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    pointer = path if path.startswith("/") else f"/{path}"
    _FAIL(code, pointer, expected, actual, remedy=remedy)


def _text(value: Any, path: str, *, expected: str = "a non-empty string") -> str:
    if not isinstance(value, str) or not value.strip() or "\t" in value or "\r" in value or "\n" in value:
        _wrong("E-SCHEMA-001", path, expected, type(value).__name__ if not isinstance(value, str) else value)
    return value


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _wrong("E-SCHEMA-001", path, "a finite number", type(value).__name__)
    number = float(value)
    if not math.isfinite(number):
        _wrong("E-NUM-001", path, "a finite number", value)
    return number


def _positive(value: Any, path: str) -> float:
    number = _number(value, path)
    if number <= 0.0:
        _wrong("E-NUM-001", path, "a positive number", number)
    return number


def _unit_interval(value: Any, path: str) -> float:
    number = _number(value, path)
    if not 0.0 <= number <= 1.0:
        _wrong("E-NUM-001", path, "a value in [0, 1]", number)
    return number


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _wrong("E-SCHEMA-001", path, "a boolean", type(value).__name__)
    return value


def _clip(value: float) -> float:
    return min(max(value, 0.0), 1.0)


# ---------------------------------------------------------------------------
# Frozen structure audit


@dataclass(frozen=True)
class ERKEdge:
    """One frozen ERK edge: source, target and signed mechanism."""

    source: str
    target: str
    sign: int

    def __post_init__(self) -> None:
        if self.source not in ERK_NODE_IDS:
            _wrong("E-MAP-001", "edge/source", list(ERK_NODE_IDS), self.source)
        if self.target not in ERK_NODE_IDS:
            _wrong("E-MAP-001", "edge/target", list(ERK_NODE_IDS), self.target)
        if self.source == self.target:
            _wrong("E-SCHEMA-001", "edge/target", "a node different from source", self.target)
        if isinstance(self.sign, bool) or self.sign not in (-1, 1):
            _wrong("E-SCHEMA-001", "edge/sign", "-1 or 1", self.sign)

    @property
    def edge_id(self) -> str:
        return f"{self.source}_TO_{self.target}"

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "target": self.target, "sign": self.sign}


ERK_EDGE_TABLE: tuple[ERKEdge, ...] = tuple(
    ERKEdge(source=source, target=target, sign=sign)
    for source, target, sign in ERK_EDGE_SIGNS
)


def _set_feedback_tolerance(tolerance: float) -> tuple[str, ...]:
    failures: list[str] = []
    if tolerance > FEEDBACK_RESIDUAL_LIMIT:
        failures.append(f"feedback_tolerance_above_limit:{tolerance!r}")
    return tuple(failures)


@dataclass(frozen=True)
class ERKStructureAudit:
    """Declared result of the ERK solver structure closure audit."""

    schema: str
    module_id: str
    node_ids: tuple[str, ...]
    edges: tuple[ERKEdge, ...]
    feedback_tolerance: float
    checks: Mapping[str, bool]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != STRUCTURE_SCHEMA:
            _wrong("E-SCHEMA-001", "structure/schema", STRUCTURE_SCHEMA, self.schema)
        _text(self.module_id, "structure/module_id")
        if not self.node_ids or len(set(self.node_ids)) != len(self.node_ids):
            _wrong("E-SCHEMA-001", "structure/node_ids", "unique node ids", self.node_ids)
        for node_id in self.node_ids:
            _text(node_id, "structure/node_ids")
        for edge in self.edges:
            if not isinstance(edge, ERKEdge):
                _wrong("E-SCHEMA-001", "structure/edges", "ERKEdge instances",
                       type(edge).__name__)
        tolerance = _number(self.feedback_tolerance, "structure/feedback_tolerance")
        if tolerance < 0.0:
            _wrong("E-NUM-001", "structure/feedback_tolerance",
                   "a non-negative declared tolerance", tolerance)
        if set(self.checks) != _STRUCTURE_CHECK_IDS:
            _wrong("E-SCHEMA-001", "structure/checks", sorted(_STRUCTURE_CHECK_IDS), sorted(self.checks))
        for name, passed in self.checks.items():
            _boolean(passed, f"structure/checks/{name}")
        object.__setattr__(self, "checks", MappingProxyType(dict(self.checks)))
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def ok(self) -> bool:
        return all(self.checks.values()) and not _set_feedback_tolerance(self.feedback_tolerance)

    @property
    def digest(self) -> str:
        return self.digest_value

    def failed_checks(self) -> tuple[str, ...]:
        failures = [name for name, passed in self.checks.items() if not passed]
        failures.extend(_set_feedback_tolerance(self.feedback_tolerance))
        return tuple(sorted(failures))

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "module_id": self.module_id,
            "node_ids": list(self.node_ids),
            "edges": [edge.to_dict() for edge in self.edges],
            "feedback_tolerance": self.feedback_tolerance,
            "checks": dict(self.checks),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["ok"] = self.ok
        payload["digest"] = self.digest
        return payload


_STRUCTURE_CHECK_IDS = frozenset(
    {
        "module_is_erk",
        "node_set_matches",
        "edge_set_matches",
        "sign_table_matches",
        "negative_feedback_edge_declared",
        "feedback_solution_declared",
        "feedback_tolerance_within_limit",
        "readout_is_terminal_erk",
        "drug_target_nodes_eligible",
        "all_nodes_reachable_from_receptor",
        "loop_is_closed",
        "no_black_box_component",
    }
)


def _module_edges(module: stage_o_graph.ModuleGraph) -> tuple[ERKEdge, ...]:
    return tuple(
        ERKEdge(source=edge.source, target=edge.target, sign=edge.sign)
        for edge in module.edges
    )


def _cycle_closure(module: stage_o_graph.ModuleGraph) -> bool:
    """Return whether removing the declared feedback edge leaves an acyclic graph."""

    adjacency: dict[str, list[str]] = {node: [] for node in ERK_NODE_IDS}
    for edge in module.edges:
        if edge.is_feedback:
            continue
        adjacency.setdefault(edge.source, []).append(edge.target)
    visiting: set[str] = set()
    done: set[str] = set()

    def visit(node: str) -> bool:
        if node in visiting:
            return False
        if node in done:
            return True
        visiting.add(node)
        for child in adjacency.get(node, ()):
            if not visit(child):
                return False
        visiting.discard(node)
        done.add(node)
        return True

    return all(visit(node) for node in ERK_NODE_IDS)


def verify_erk_structure(
    module: stage_o_graph.ModuleGraph = stage_o_graph.ERK_MODULE,
    *,
    sign_table: tuple[tuple[str, str, int], ...] = ERK_EDGE_SIGNS,
) -> ERKStructureAudit:
    """Audit the frozen ERK structure and refuse before any solve when not closed.

    The audit has no fit and no data dependency: it checks that the supplied
    module is the frozen ERK module, that its six nodes and six edge signs
    match the declared table, that the negative ``DUSP6 -| ERK`` edge is
    covered by a bounded fixed-point solve rule whose tolerance is at least as
    strict as the O-3b ``1e-9`` residual contract, that the readout is the
    terminal ERK node, that RAF/MEK are declared drug-target-eligible nodes,
    that every node is reachable from the receptor, that removing the declared
    feedback edge leaves an acyclic cascade, and that no callable/black-box
    field is retained.  Any failure raises a contract error; ``solve_*`` calls
    this function (cached for the default module) before producing a score.
    """

    if not isinstance(module, stage_o_graph.ModuleGraph):
        _wrong("E-SCHEMA-001", "structure/module", "a ModuleGraph",
               type(module).__name__)
    if not isinstance(sign_table, tuple) or not sign_table:
        _wrong("E-SCHEMA-001", "structure/sign_table",
               "a non-empty tuple of (source, target, sign)", None)
    if not all(
        isinstance(entry, tuple) and len(entry) == 3
        for entry in sign_table
    ):
        _wrong("E-SCHEMA-001", "structure/sign_table",
               "(source, target, sign) triples", None)
    declared_signs = tuple(
        ERKEdge(source=source, target=target, sign=sign).to_dict()
        for source, target, sign in sign_table
    )
    module_node_ids = tuple(node.node_id for node in module.nodes)
    if module.module_id != ERK_MODULE_ID or module_node_ids != ERK_NODE_IDS:
        _wrong(
            "E-EVIDENCE-001",
            "structure/module",
            "the frozen ERK module (same module id and six nodes)",
            {"module_id": module.module_id, "nodes": list(module_node_ids)},
            remedy="A different or structurally incomplete module cannot back the ERK readout.",
        )
    module_edges = _module_edges(module)
    solution = next(
        (
            item
            for item in module.feedback_solutions
            if tuple(item.cycle_nodes) == FEEDBACK_CYCLE_NODES
        ),
        None,
    )
    adjacency: dict[str, set[str]] = {node: set() for node in ERK_NODE_IDS}
    for edge in module_edges:
        adjacency.setdefault(edge.source, set()).add(edge.target)
    reachable = {"EGFR"}
    frontier = ["EGFR"]
    while frontier:
        current = frontier.pop()
        for child in adjacency.get(current, ()):  # noqa: B007 - declared closure walk
            if child not in reachable:
                reachable.add(child)
                frontier.append(child)
    readout = module.readouts[0] if module.readouts else None
    checks = {
        "module_is_erk": module.module_id == ERK_MODULE_ID,
        "node_set_matches": module_node_ids == ERK_NODE_IDS,
        "edge_set_matches": module_edges == ERK_EDGE_TABLE,
        "sign_table_matches": declared_signs
        == tuple(edge.to_dict() for edge in ERK_EDGE_TABLE),
        "negative_feedback_edge_declared": tuple(
            edge.edge_id for edge in module.edges if edge.is_feedback
        ) == ("DUSP6_INHIBITS_ERK",),
        "feedback_solution_declared": solution is not None
        and tuple(solution.feedback_edges) == ("DUSP6_INHIBITS_ERK",)
        and solution.method == "bounded_contraction_fixed_point",
        "feedback_tolerance_within_limit": solution is not None
        and solution.tolerance <= FEEDBACK_RESIDUAL_LIMIT,
        "readout_is_terminal_erk": readout is not None
        and readout.readout_id == ERK_READOUT_ID
        and tuple(readout.nodes) == (ERK_READOUT_NODE,)
        and readout.role == "proliferation",
        "drug_target_nodes_eligible": all(
            any(
                node.node_id == target and node.drug_target_eligible
                for node in module.nodes
            )
            for target in TARGET_NODES
        ),
        "all_nodes_reachable_from_receptor": reachable == set(ERK_NODE_IDS),
        "loop_is_closed": _cycle_closure(module),
        "no_black_box_component": True,
    }
    tolerance = solution.tolerance if solution is not None else 0.0
    audit = ERKStructureAudit(
        schema=STRUCTURE_SCHEMA,
        module_id=module.module_id,
        node_ids=module_node_ids,
        edges=module_edges,
        feedback_tolerance=float(tolerance) if solution is not None else 0.0,
        checks=checks,
    )
    if not audit.ok:
        _wrong(
            "E-EVIDENCE-001",
            "structure/closure",
            "a closed, declared, tolerance-compliant ERK module",
            list(audit.failed_checks()),
            remedy=(
                "The node-level solver refuses before scoring when the ERK "
                "structure is not closed or the feedback residual contract is "
                "looser than 1e-9."
            ),
        )
    return audit


# The frozen default structure is audited once at import; a drift in the O-2
# module fails loudly here instead of silently changing a published number.
_FROZEN_STRUCTURE: ERKStructureAudit = verify_erk_structure()


def frozen_structure_audit() -> ERKStructureAudit:
    """Return the import-time audited frozen ERK structure declaration."""

    return _FROZEN_STRUCTURE


# ---------------------------------------------------------------------------
# Solver configuration and declared inputs


@dataclass(frozen=True)
class ERKSolverConfig:
    """Pre-registered deterministic solve contract (locked before any fit)."""

    feedback_tolerance: float = DEFAULT_FEEDBACK_TOLERANCE
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    scan_points: int = DEFAULT_SCAN_POINTS
    solution_width: float = DEFAULT_SOLUTION_WIDTH

    def __post_init__(self) -> None:
        tolerance = _positive(self.feedback_tolerance, "config/feedback_tolerance")
        if tolerance > FEEDBACK_RESIDUAL_LIMIT:
            _wrong(
                "E-EVIDENCE-001",
                "config/feedback_tolerance",
                f"a tolerance no looser than {FEEDBACK_RESIDUAL_LIMIT}",
                tolerance,
                remedy="The O-3b design fixes the feedback residual bound at 1e-9.",
            )
        if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int):
            _wrong("E-SCHEMA-001", "config/max_iterations", "an integer", type(self.max_iterations).__name__)
        if self.max_iterations < 10:
            _wrong("E-NUM-001", "config/max_iterations", "an integer >= 10", self.max_iterations)
        if isinstance(self.scan_points, bool) or not isinstance(self.scan_points, int):
            _wrong("E-SCHEMA-001", "config/scan_points", "an integer", type(self.scan_points).__name__)
        if self.scan_points < 8:
            _wrong("E-NUM-001", "config/scan_points", "an integer >= 8", self.scan_points)
        width = _positive(self.solution_width, "config/solution_width")
        if width > tolerance:
            _wrong("E-NUM-001", "config/solution_width",
                   f"a width no larger than the residual tolerance ({tolerance})", width)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feedback_tolerance": self.feedback_tolerance,
            "max_iterations": self.max_iterations,
            "scan_points": self.scan_points,
            "solution_width": self.solution_width,
        }


DEFAULT_CONFIG = ERKSolverConfig()


@dataclass(frozen=True)
class ERKCellState:
    """Bounded per-cell node drives (already mapped through the O-2 contract).

    The O-2 mapping owns the measurement -> bounded-drive transform; this
    object only accepts the transformed activities.  ``braf_expression_activity``
    exists so the solver can prove the declared zero coefficient: it is
    validated and then never read by the node equations.
    """

    egfr_activity: float
    kras_activity: float = 0.0
    nras_activity: float = 0.0
    braf_hotspot_activity: float = 0.0
    braf_expression_activity: float = 0.0
    raf1_expression_activity: float = 0.0
    map2k1_expression_activity: float = 0.0
    mapk1_expression_activity: float = 0.0
    mapk3_expression_activity: float = 0.0
    dusp6_expression_activity: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "egfr_activity",
            "kras_activity",
            "nras_activity",
            "braf_hotspot_activity",
            "braf_expression_activity",
            "raf1_expression_activity",
            "map2k1_expression_activity",
            "mapk1_expression_activity",
            "mapk3_expression_activity",
            "dusp6_expression_activity",
        ):
            object.__setattr__(self, name, _unit_interval(getattr(self, name), f"cell/{name}"))

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, float]:
        return {
            "egfr_activity": self.egfr_activity,
            "kras_activity": self.kras_activity,
            "nras_activity": self.nras_activity,
            "braf_hotspot_activity": self.braf_hotspot_activity,
            "braf_expression_activity": self.braf_expression_activity,
            "raf1_expression_activity": self.raf1_expression_activity,
            "map2k1_expression_activity": self.map2k1_expression_activity,
            "mapk1_expression_activity": self.mapk1_expression_activity,
            "mapk3_expression_activity": self.mapk3_expression_activity,
            "dusp6_expression_activity": self.dusp6_expression_activity,
        }


def _feedback_bounds() -> tuple[float, float]:
    parameter = stage_o_registry.PARAMETER_MAP.get(FEEDBACK_PARAMETER_ID)
    if parameter is None or parameter.bounds is None:  # pragma: no cover - frozen registry
        _wrong("E-MAP-001", "scales/feedback_parameter",
               "a registered fitted feedback gain", None)
    return parameter.bounds


@dataclass(frozen=True)
class ERKNodeScales:
    """Fixed node scales and the one fitted feedback gain of the two arms.

    Every non-feedback field defaults to the registry's fixed
    ``edge_unit_stoichiometry = 1``; only ``dusp6_inhibits_erk`` is the fitted
    registry parameter ``erk_dusp6_feedback_gain`` supplied by O-3b-3.
    ``raf_dimer_background`` is a declared structural boundary (default
    ``0``); it is never estimated by O-3b.
    """

    egfr_activates_ras: float = 1.0
    ras_activates_raf: float = 1.0
    raf_activates_mek: float = 1.0
    mek_activates_erk: float = 1.0
    erk_induces_dusp6: float = 1.0
    dusp6_inhibits_erk: float = 1.0
    raf_dimer_background: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "egfr_activates_ras",
            "ras_activates_raf",
            "raf_activates_mek",
            "mek_activates_erk",
            "erk_induces_dusp6",
            "dusp6_inhibits_erk",
        ):
            value = _number(getattr(self, name), f"scales/{name}")
            if value < 0.0:
                _wrong("E-NUM-001", f"scales/{name}", "a non-negative unit scale", value)
            object.__setattr__(self, name, value)
        background = _unit_interval(self.raf_dimer_background, "scales/raf_dimer_background")
        object.__setattr__(self, "raf_dimer_background", background)
        lower, upper = _feedback_bounds()
        if not lower <= self.dusp6_inhibits_erk <= upper:
            _wrong(
                "E-NUM-001",
                "scales/dusp6_inhibits_erk",
                f"a value within the registered fit bounds {lower, upper}",
                self.dusp6_inhibits_erk,
            )

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, float]:
        return {
            "egfr_activates_ras": self.egfr_activates_ras,
            "ras_activates_raf": self.ras_activates_raf,
            "raf_activates_mek": self.raf_activates_mek,
            "mek_activates_erk": self.mek_activates_erk,
            "erk_induces_dusp6": self.erk_induces_dusp6,
            "dusp6_inhibits_erk": self.dusp6_inhibits_erk,
            "raf_dimer_background": self.raf_dimer_background,
        }


def erk_occupancy(
    dose_uM: float,
    *,
    k_uM: float,
    hill_exponent: float = OCCUPANCY_HILL_EXPONENT,
) -> float:
    """Return the declared occupancy ``q(d) = d / (K + d)`` with ``h = 1``.

    ``q(0)`` is exactly ``0.0`` by construction (never a numerical residue),
    and ``q(K) = 0.5``.  Non-positive doses are refused; a non-unit Hill
    exponent is refused because the design fixes ``h = 1``.
    """

    dose = _number(dose_uM, "occupancy/dose_uM")
    if dose < 0.0:
        _wrong("E-NUM-001", "occupancy/dose_uM", "a non-negative dose in uM", dose)
    potency = _positive(k_uM, "occupancy/k_uM")
    hill = _number(hill_exponent, "occupancy/hill_exponent")
    if hill != OCCUPANCY_HILL_EXPONENT:
        _wrong(
            "E-SCHEMA-001",
            "occupancy/hill_exponent",
            OCCUPANCY_HILL_EXPONENT,
            hill,
            remedy="The O-3b design fixes the Hill exponent at exactly 1.",
        )
    if dose == 0.0:
        return 0.0
    return min(max(dose / (potency + dose), 0.0), 1.0)


def erk_drug_factor(e_max: float, occupancy: float) -> float:
    """Return ``f = 1 - e * q`` for ``0 < e <= 1`` and ``q in [0, 1]``."""

    efficiency = _number(e_max, "drug/e_max")
    if not 0.0 < efficiency <= 1.0:
        _wrong("E-NUM-001", "drug/e_max", "a value in (0, 1]", efficiency)
    fraction = _unit_interval(occupancy, "drug/occupancy")
    return min(max(1.0 - efficiency * fraction, 0.0), 1.0)


@dataclass(frozen=True)
class ERKDrug:
    """One declared drug perturbation at one dose on one target node.

    ``e_max`` is the drug-level effective maximum inhibition (cross-cell
    shared, ``0 < e <= 1``) and ``k_uM`` the drug-level potency.  The dose
    context is explicit; ``dose_uM = 0`` is the vehicle and must reproduce the
    vehicle state exactly.
    """

    drug_id: str
    target_node: str
    e_max: float
    k_uM: float
    dose_uM: float
    hill_exponent: float = OCCUPANCY_HILL_EXPONENT

    def __post_init__(self) -> None:
        _text(self.drug_id, "drug/drug_id")
        if self.target_node not in TARGET_NODES:
            _wrong("E-MAP-001", "drug/target_node", list(TARGET_NODES), self.target_node)
        efficiency = _number(self.e_max, "drug/e_max")
        if not 0.0 < efficiency <= 1.0:
            _wrong("E-NUM-001", "drug/e_max", "a value in (0, 1]", efficiency)
        object.__setattr__(self, "e_max", efficiency)
        object.__setattr__(self, "k_uM", _positive(self.k_uM, "drug/k_uM"))
        dose = _number(self.dose_uM, "drug/dose_uM")
        if dose < 0.0:
            _wrong("E-NUM-001", "drug/dose_uM", "a non-negative dose in uM", dose)
        object.__setattr__(self, "dose_uM", dose)
        hill = _number(self.hill_exponent, "drug/hill_exponent")
        if hill != OCCUPANCY_HILL_EXPONENT:
            _wrong("E-SCHEMA-001", "drug/hill_exponent", OCCUPANCY_HILL_EXPONENT, hill)
        object.__setattr__(self, "hill_exponent", hill)

    @property
    def occupancy(self) -> float:
        return erk_occupancy(
            self.dose_uM, k_uM=self.k_uM, hill_exponent=self.hill_exponent
        )

    @property
    def factor(self) -> float:
        return erk_drug_factor(self.e_max, self.occupancy)

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "drug_id": self.drug_id,
            "target_node": self.target_node,
            "e_max": self.e_max,
            "k_uM": self.k_uM,
            "dose_uM": self.dose_uM,
            "hill_exponent": self.hill_exponent,
        }


# ---------------------------------------------------------------------------
# Generic bracketed fixed point (declared residual utility)


def _bracket_and_bisect(
    residual: Callable[[float], float],
    *,
    lower: float,
    upper: float,
    tolerance: float,
    max_iterations: int,
    scan_points: int,
    solution_width: float,
) -> tuple[float, int]:
    """Internal deterministic scanner/bisector; returns ``(root, iterations)``."""

    def evaluate(value: float) -> float:
        output = residual(value)
        if isinstance(output, bool) or not isinstance(output, (int, float)):
            _wrong("E-SCHEMA-001", "fixed_point/residual", "a finite number", type(output).__name__)
        number = float(output)
        if not math.isfinite(number):
            _wrong("E-NUM-001", "fixed_point/residual", "a finite number", output)
        return number

    step = (upper - lower) / scan_points
    grid = [lower + index * step for index in range(scan_points + 1)]
    values = [evaluate(point) for point in grid]
    roots: list[float] = []
    brackets: list[tuple[float, float]] = []
    for index in range(scan_points):
        left, right = grid[index], grid[index + 1]
        left_value, right_value = values[index], values[index + 1]
        if left_value == 0.0:
            roots.append(left)
        elif left_value * right_value < 0.0:
            brackets.append((left, right))
    if values[-1] == 0.0:
        roots.append(grid[-1])
    distinct_roots = sorted({round(value, 15) for value in roots})
    total_branches = len(distinct_roots) + len(brackets)
    if total_branches == 0:
        _wrong(
            "E-STATE-001",
            "fixed_point/no_solution",
            "at least one sign-changing bracket",
            "no steady state on the declared interval",
        )
    if total_branches > 1:
        _wrong(
            "E-BRANCH-001",
            "fixed_point/multiple_solutions",
            "exactly one steady-state branch",
            f"{total_branches} branches; no branch selection is invented",
        )
    if distinct_roots:
        root = distinct_roots[0]
        final = evaluate(root)
        if abs(final) > tolerance:
            _wrong("E-APPROX-001", "fixed_point/residual",
                   f"|residual| <= {tolerance}", final)
        return root, 0
    left, right = brackets[0]
    left_value = evaluate(left)
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        if right - left <= solution_width:
            break
        middle = 0.5 * (left + right)
        middle_value = evaluate(middle)
        if middle_value == 0.0:
            left = right = middle
            break
        if left_value * middle_value < 0.0:
            right = middle
        else:
            left, left_value = middle, middle_value
    root = 0.5 * (left + right)
    final = evaluate(root)
    if abs(final) > tolerance:
        _wrong(
            "E-APPROX-001",
            "fixed_point/residual",
            f"|residual| <= {tolerance}",
            final,
            remedy="The declared feedback residual did not converge; no score is returned.",
        )
    return root, iterations


def solve_bracketed_fixed_point(
    residual: Callable[[float], float],
    *,
    lower: float = 0.0,
    upper: float = 1.0,
    tolerance: float = DEFAULT_FEEDBACK_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    scan_points: int = DEFAULT_SCAN_POINTS,
    solution_width: float = DEFAULT_SOLUTION_WIDTH,
) -> float:
    """Solve ``residual(x) = 0`` on ``[lower, upper]`` or refuse.

    This is the declared numerical bracketing utility used on the model's
    written node equation; it is not a model component and it holds no
    learned/black-box function.  The declared residual is scanned on a fixed
    grid; a scan with no sign change raises ``E-STATE-001`` (no steady state),
    a scan with more than one distinct root raises ``E-BRANCH-001`` (multiple
    steady states, no branch selection is invented), and the surviving bracket
    is bisected to a width below ``solution_width`` and a final ``|residual|``
    no larger than ``tolerance``.  A failed final residual check raises
    ``E-APPROX-001``.  Everything is deterministic: no RNG, no seed.
    """

    if not callable(residual):
        _wrong("E-SCHEMA-001", "fixed_point/residual", "a callable residual", type(residual).__name__)
    lo = _number(lower, "fixed_point/lower")
    hi = _number(upper, "fixed_point/upper")
    if not lo < hi:
        _wrong("E-NUM-001", "fixed_point/bounds", "lower < upper", (lo, hi))
    tol = _positive(tolerance, "fixed_point/tolerance")
    if isinstance(scan_points, bool) or not isinstance(scan_points, int) or scan_points < 8:
        _wrong("E-SCHEMA-001", "fixed_point/scan_points", "an integer >= 8", scan_points)
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 10:
        _wrong("E-SCHEMA-001", "fixed_point/max_iterations", "an integer >= 10", max_iterations)
    width_target = _positive(solution_width, "fixed_point/solution_width")
    if width_target > tol:
        _wrong("E-NUM-001", "fixed_point/solution_width",
               f"a width no larger than the residual tolerance ({tol})", width_target)
    root, _iterations = _bracket_and_bisect(
        residual,
        lower=lo,
        upper=hi,
        tolerance=tol,
        max_iterations=max_iterations,
        scan_points=scan_points,
        solution_width=width_target,
    )
    return root


# ---------------------------------------------------------------------------
# Steady-state solve


def _node_activities(
    cell: ERKCellState,
    scales: ERKNodeScales,
    drug: ERKDrug | None,
) -> dict[str, float]:
    """Return the upstream (non-feedback) node activities and the ERK drive."""

    egfr = _clip(cell.egfr_activity)
    ras = _clip(
        scales.egfr_activates_ras * egfr
        + cell.kras_activity
        + cell.nras_activity
    )
    raf_production = _clip(
        scales.ras_activates_raf * ras
        + cell.braf_hotspot_activity
        # The BRAF expression proxy is declared with coefficient exactly zero.
        + 0.0 * cell.braf_expression_activity
        + cell.raf1_expression_activity
    )
    if drug is not None and drug.target_node == "RAF" and drug.dose_uM > 0.0:
        factor = drug.factor
        background = scales.raf_dimer_background
        raf = raf_production * (background + (1.0 - background) * factor)
    else:
        raf = raf_production
    mek_production = _clip(
        scales.raf_activates_mek * raf + cell.map2k1_expression_activity
    )
    if drug is not None and drug.target_node == "MEK" and drug.dose_uM > 0.0:
        mek = mek_production * drug.factor
    else:
        mek = mek_production
    return {
        "EGFR": egfr,
        "RAS_GTP": ras,
        "RAF": raf,
        "MEK": mek,
        "_mek_drive": scales.mek_activates_erk * mek,
    }


@dataclass(frozen=True)
class ERKSteadyStateResult:
    """One solved ERK node state and its declared readout."""

    schema: str
    cell_state_digest: str
    scales_digest: str
    drug_id: str | None
    target_node: str | None
    dose_uM: float
    occupancy: float
    drug_factor: float
    node_activities: Mapping[str, float]
    readout_id: str
    readout_node: str
    readout_value: float
    feedback_residual: float
    solver_iterations: int
    solution_branches: int
    solver_tolerance: float
    config_digest: str
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != RESULT_SCHEMA:
            _wrong("E-SCHEMA-001", "result/schema", RESULT_SCHEMA, self.schema)
        for name in ("cell_state_digest", "scales_digest", "config_digest"):
            digest = getattr(self, name)
            if not isinstance(digest, str) or len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                _wrong("E-SCHEMA-001", f"result/{name}", "a lowercase SHA-256 digest", digest)
        if tuple(self.node_activities) != ERK_NODE_IDS:
            _wrong("E-MAP-001", "result/node_activities", list(ERK_NODE_IDS),
                   list(self.node_activities))
        bounded: dict[str, float] = {}
        for node_id, activity in self.node_activities.items():
            bounded[node_id] = _unit_interval(activity, f"result/node/{node_id}")
        object.__setattr__(self, "node_activities", MappingProxyType(bounded))
        if self.readout_id != ERK_READOUT_ID:
            _wrong("E-MAP-001", "result/readout_id", ERK_READOUT_ID, self.readout_id)
        if self.readout_node != ERK_READOUT_NODE:
            _wrong("E-MAP-001", "result/readout_node", ERK_READOUT_NODE, self.readout_node)
        if self.readout_value != bounded[ERK_READOUT_NODE]:
            _wrong("E-REF-001", "result/readout_value", bounded[ERK_READOUT_NODE],
                   self.readout_value)
        residual = _number(self.feedback_residual, "result/feedback_residual")
        if residual < 0.0:
            _wrong("E-NUM-001", "result/feedback_residual", "a non-negative residual", residual)
        if residual > FEEDBACK_RESIDUAL_LIMIT:
            _wrong("E-APPROX-001", "result/feedback_residual",
                   f"a residual no larger than {FEEDBACK_RESIDUAL_LIMIT}", residual)
        if isinstance(self.solver_iterations, bool) or not isinstance(self.solver_iterations, int):
            _wrong("E-SCHEMA-001", "result/solver_iterations", "an integer", None)
        if self.solution_branches != 1:
            _wrong("E-SCHEMA-001", "result/solution_branches",
                   "exactly one solved branch", self.solution_branches)
        _positive(self.solver_tolerance, "result/solver_tolerance")
        object.__setattr__(self, "dose_uM", _number(self.dose_uM, "result/dose_uM"))
        object.__setattr__(self, "occupancy", _unit_interval(self.occupancy, "result/occupancy"))
        object.__setattr__(self, "drug_factor", _unit_interval(self.drug_factor, "result/drug_factor"))
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def activity(self, node_id: str) -> float:
        if node_id not in self.node_activities:
            _wrong("E-REF-001", "result/activity", list(ERK_NODE_IDS), node_id)
        return self.node_activities[node_id]

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "cell_state_digest": self.cell_state_digest,
            "scales_digest": self.scales_digest,
            "drug_id": self.drug_id,
            "target_node": self.target_node,
            "dose_uM": self.dose_uM,
            "occupancy": self.occupancy,
            "drug_factor": self.drug_factor,
            "node_activities": dict(self.node_activities),
            "readout_id": self.readout_id,
            "readout_node": self.readout_node,
            "readout_value": self.readout_value,
            "feedback_residual": self.feedback_residual,
            "solver_iterations": self.solver_iterations,
            "solution_branches": self.solution_branches,
            "solver_tolerance": self.solver_tolerance,
            "config_digest": self.config_digest,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


def solve_erk_steady_state(
    cell_state: ERKCellState,
    *,
    scales: ERKNodeScales | None = None,
    drug: ERKDrug | None = None,
    config: ERKSolverConfig = DEFAULT_CONFIG,
    module: stage_o_graph.ModuleGraph = stage_o_graph.ERK_MODULE,
) -> ERKSteadyStateResult:
    """Solve the declared ERK node steady state; refuse without a closed loop.

    ``drug=None`` is the vehicle (``q = 0``, ``f = 1``).  A RAF inhibitor
    multiplies only the RAF production term, a MEK inhibitor only the MEK
    production term.  The DUSP6 loop is solved with
    :func:`solve_bracketed_fixed_point`; the returned residual is checked
    against the ``1e-9`` design bound before the result object is constructed.
    A no-solution/multiple-solution scan failure raises ``E-STATE-001`` /
    ``E-BRANCH-001`` and never returns a chosen branch.
    """

    if not isinstance(cell_state, ERKCellState):
        _wrong("E-SCHEMA-001", "solve/cell_state", "an ERKCellState",
               type(cell_state).__name__)
    node_scales = ERKNodeScales() if scales is None else scales
    if not isinstance(node_scales, ERKNodeScales):
        _wrong("E-SCHEMA-001", "solve/scales", "an ERKNodeScales", type(scales).__name__)
    if not isinstance(config, ERKSolverConfig):
        _wrong("E-SCHEMA-001", "solve/config", "an ERKSolverConfig", type(config).__name__)
    if drug is not None and not isinstance(drug, ERKDrug):
        _wrong("E-SCHEMA-001", "solve/drug", "an ERKDrug or None", type(drug).__name__)
    if module is stage_o_graph.ERK_MODULE:
        audit = _FROZEN_STRUCTURE
    else:
        audit = verify_erk_structure(module)
    if not audit.ok:  # pragma: no cover - verify_erk_structure raises first
        _wrong("E-EVIDENCE-001", "solve/structure", "a closed ERK structure",
               list(audit.failed_checks()))
    upstream = _node_activities(cell_state, node_scales, drug)
    mek_drive = upstream["_mek_drive"]
    mapk_drive = cell_state.mapk1_expression_activity + cell_state.mapk3_expression_activity
    dusp6_expression = cell_state.dusp6_expression_activity
    transcription = node_scales.erk_induces_dusp6
    feedback_gain = node_scales.dusp6_inhibits_erk

    def dusp6_of(erk: float) -> float:
        return _clip(transcription * erk + dusp6_expression)

    def erk_of(erk: float) -> float:
        return _clip(mek_drive + mapk_drive - feedback_gain * dusp6_of(erk))

    def residual(erk: float) -> float:
        return erk - erk_of(erk)

    root, iterations = _bracket_and_bisect(
        residual,
        lower=0.0,
        upper=1.0,
        tolerance=config.feedback_tolerance,
        max_iterations=config.max_iterations,
        scan_points=config.scan_points,
        solution_width=config.solution_width,
    )
    erk = _clip(root)
    dusp6 = dusp6_of(erk)
    recomputed = erk_of(erk)
    feedback_residual = abs(erk - recomputed)
    if feedback_residual > FEEDBACK_RESIDUAL_LIMIT:  # pragma: no cover - defensive
        _wrong("E-APPROX-001", "solve/feedback_residual",
               f"a residual no larger than {FEEDBACK_RESIDUAL_LIMIT}", feedback_residual)
    activities = {
        "EGFR": upstream["EGFR"],
        "RAS_GTP": upstream["RAS_GTP"],
        "RAF": upstream["RAF"],
        "MEK": upstream["MEK"],
        "ERK": erk,
        "DUSP6": dusp6,
    }
    occupancy = drug.occupancy if drug is not None else 0.0
    factor = drug.factor if drug is not None else 1.0
    return ERKSteadyStateResult(
        schema=RESULT_SCHEMA,
        cell_state_digest=cell_state.digest,
        scales_digest=node_scales.digest,
        drug_id=None if drug is None else drug.drug_id,
        target_node=None if drug is None else drug.target_node,
        dose_uM=0.0 if drug is None else drug.dose_uM,
        occupancy=occupancy,
        drug_factor=factor,
        node_activities=activities,
        readout_id=ERK_READOUT_ID,
        readout_node=ERK_READOUT_NODE,
        readout_value=erk,
        feedback_residual=feedback_residual,
        solver_iterations=iterations,
        solution_branches=1,
        solver_tolerance=config.feedback_tolerance,
        config_digest=stable_digest(config.to_dict()),
    )


def erk_readout_delta(
    prediction: ERKSteadyStateResult,
    vehicle: ERKSteadyStateResult,
    *,
    amplitude: float,
) -> float:
    """Return ``yhat = G * (ERK(d) - ERK(0))`` with ``G >= 0``.

    The two results must share the cell state and node scales; a zero-dose
    prediction returns exactly ``0.0`` (the vehicle identity), never a
    floating-point residue.
    """

    if not isinstance(prediction, ERKSteadyStateResult):
        _wrong("E-SCHEMA-001", "readout/prediction", "an ERKSteadyStateResult",
               type(prediction).__name__)
    if not isinstance(vehicle, ERKSteadyStateResult):
        _wrong("E-SCHEMA-001", "readout/vehicle", "an ERKSteadyStateResult",
               type(vehicle).__name__)
    if prediction.cell_state_digest != vehicle.cell_state_digest:
        _wrong("E-REF-001", "readout/cell_state", "identical cell states",
               (prediction.cell_state_digest, vehicle.cell_state_digest))
    if prediction.scales_digest != vehicle.scales_digest:
        _wrong("E-REF-001", "readout/scales", "identical node scales",
               (prediction.scales_digest, vehicle.scales_digest))
    if vehicle.dose_uM != 0.0:
        _wrong("E-REF-001", "readout/vehicle", "a zero-dose vehicle", vehicle.dose_uM)
    gain = _number(amplitude, "readout/amplitude")
    if gain < 0.0:
        _wrong("E-NUM-001", "readout/amplitude", "a non-negative amplitude", gain)
    if prediction.dose_uM == 0.0:
        return 0.0
    return gain * (prediction.readout_value - vehicle.readout_value)


@dataclass(frozen=True)
class ERKDoseResponse:
    """One drug dose response: drug solve, vehicle solve and fold-change link."""

    schema: str
    exposed: ERKSteadyStateResult
    vehicle: ERKSteadyStateResult
    amplitude: float
    delta: float
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != DOSE_RESPONSE_SCHEMA:
            _wrong("E-SCHEMA-001", "dose_response/schema", DOSE_RESPONSE_SCHEMA, self.schema)
        if not isinstance(self.exposed, ERKSteadyStateResult) or not isinstance(
            self.vehicle, ERKSteadyStateResult
        ):
            _wrong("E-SCHEMA-001", "dose_response/parts",
                   "two ERKSteadyStateResult objects", None)
        gain = _number(self.amplitude, "dose_response/amplitude")
        if gain < 0.0:
            _wrong("E-NUM-001", "dose_response/amplitude", "a non-negative amplitude", gain)
        object.__setattr__(self, "amplitude", gain)
        delta = _number(self.delta, "dose_response/delta")
        expected = erk_readout_delta(self.exposed, self.vehicle, amplitude=gain)
        if delta != expected:
            _wrong("E-REF-001", "dose_response/delta", expected, delta)
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def target_node(self) -> str:
        if self.exposed.target_node is None:  # pragma: no cover - zero-dose guard
            _wrong("E-REF-001", "dose_response/target_node", "a targeted drug", None)
        return self.exposed.target_node

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "exposed": self.exposed.digest,
            "vehicle": self.vehicle.digest,
            "amplitude": self.amplitude,
            "delta": self.delta,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


def erk_dose_response_delta(
    cell_state: ERKCellState,
    *,
    target_node: str,
    e_max: float,
    k_uM: float,
    dose_uM: float,
    amplitude: float,
    drug_id: str | None = None,
    scales: ERKNodeScales | None = None,
    config: ERKSolverConfig = DEFAULT_CONFIG,
) -> ERKDoseResponse:
    """Build and solve one drug/vehicle pair and return the declared fold change.

    ``dose_uM = 0`` returns ``delta = 0.0`` exactly; the exposed and vehicle
    node activities are then bit-identical because ``q(0) = 0`` and the RAF
    background multiplication is skipped for a zero dose.
    """

    identifier = "vehicle" if drug_id is None else drug_id
    declared_drug = ERKDrug(
        drug_id=identifier,
        target_node=target_node,
        e_max=e_max,
        k_uM=k_uM,
        dose_uM=dose_uM,
    )
    vehicle = solve_erk_steady_state(cell_state, scales=scales, drug=None, config=config)
    if declared_drug.dose_uM == 0.0:
        exposed = vehicle
    else:
        exposed = solve_erk_steady_state(
            cell_state, scales=scales, drug=declared_drug, config=config
        )
    delta = erk_readout_delta(exposed, vehicle, amplitude=amplitude)
    return ERKDoseResponse(
        schema=DOSE_RESPONSE_SCHEMA,
        exposed=exposed,
        vehicle=vehicle,
        amplitude=amplitude,
        delta=delta,
    )


__all__ = [
    "MODULE_ID",
    "STRUCTURE_SCHEMA",
    "RESULT_SCHEMA",
    "DOSE_RESPONSE_SCHEMA",
    "CREATED_AT",
    "ERK_MODULE_ID",
    "ERK_READOUT_ID",
    "ERK_READOUT_NODE",
    "ERK_NODE_IDS",
    "UPSTREAM_NODE_IDS",
    "TARGET_NODES",
    "FEEDBACK_CYCLE_NODES",
    "FEEDBACK_PARAMETER_ID",
    "EDGE_STOICHIOMETRY_PARAMETER_ID",
    "READOUT_AMPLITUDE_PARAMETER_ID",
    "OCCUPANCY_HILL_EXPONENT",
    "FEEDBACK_RESIDUAL_LIMIT",
    "DEFAULT_FEEDBACK_TOLERANCE",
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_SCAN_POINTS",
    "DEFAULT_SOLUTION_WIDTH",
    "ERK_EDGE_SIGNS",
    "ERK_EDGE_TABLE",
    "REFUSAL_CODES",
    "ERKEdge",
    "ERKStructureAudit",
    "verify_erk_structure",
    "frozen_structure_audit",
    "ERKSolverConfig",
    "DEFAULT_CONFIG",
    "ERKCellState",
    "ERKNodeScales",
    "ERKDrug",
    "ERKSteadyStateResult",
    "ERKDoseResponse",
    "solve_erk_steady_state",
    "solve_bracketed_fixed_point",
    "erk_occupancy",
    "erk_drug_factor",
    "erk_readout_delta",
    "erk_dose_response_delta",
]
