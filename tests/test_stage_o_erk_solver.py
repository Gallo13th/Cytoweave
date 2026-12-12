"""Tests for the Stage O-3b-2 node-level ERK steady-state solver.

The tests pin the properties ``docs/design/stage-o-3b-amplitude-revision.md``
§1.1/§1.2/§4 require from O-3b-2:

* the solver is node-level: a RAF inhibitor clamps the RAF production term and
  a MEK inhibitor clamps the MEK production term, so a MEK inhibitor can never
  move the RAF/EGFR/RAS nodes (the old shared-scalar bug);
* the ``f = 1 - e_j * q(d)`` occupancy map with ``q(d) = d / (K + d)``, ``h = 1``
  is exact, ``q(0) = 0`` and zero dose reproduces the vehicle bit-for-bit;
* the DUSP6 feedback loop has a residual no larger than ``1e-9`` and no
  solution / multiple solutions are refused instead of a chosen branch;
* the structural tests (RAF clamp, MEK clamp, zeroed edge, BRAF-expression zero
  coefficient, dimer background, sign flip, non-closed structure) all behave;
* the readout ``yhat = G * (ERK(d) - ERK(0))`` scales with ``G`` and is exactly
  zero at dose zero;
* everything is deterministic and offline (no network module imported, sockets
  disabled still work).
"""

from __future__ import annotations

import ast
from dataclasses import replace
import json
from pathlib import Path
import socket
from unittest import mock

import pytest

import cytoweave.stage_o_erk_solver as solver
from cytoweave import stage_o_graph as graph
from cytoweave import stage_o_registry as registry
from cytoweave.errors import ContractError


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_o_erk_solver.py"
FORBIDDEN_NETWORK_MODULES = frozenset(
    {"aiohttp", "ftplib", "http", "httpx", "requests", "socket", "smtplib", "ssl", "urllib"}
)


def _cell(**overrides) -> solver.ERKCellState:
    values = {"egfr_activity": 0.5}
    values.update(overrides)
    return solver.ERKCellState(**values)


def _raf_drug(dose: float, *, e: float = 1.0, k: float = 1.0, drug_id: str = "raf-1") -> solver.ERKDrug:
    return solver.ERKDrug(
        drug_id=drug_id, target_node="RAF", e_max=e, k_uM=k, dose_uM=dose
    )


def _mek_drug(dose: float, *, e: float = 1.0, k: float = 1.0, drug_id: str = "mek-1") -> solver.ERKDrug:
    return solver.ERKDrug(
        drug_id=drug_id, target_node="MEK", e_max=e, k_uM=k, dose_uM=dose
    )


# ---------------------------------------------------------------------------
# Frozen structure


def test_frozen_structure_audit_passes_and_is_deterministic() -> None:
    audit = solver.verify_erk_structure()
    assert audit.ok is True
    assert audit.module_id == graph.ERK_MODULE.module_id
    assert audit.node_ids == solver.ERK_NODE_IDS
    assert tuple(edge.to_dict() for edge in audit.edges) == tuple(
        edge.to_dict() for edge in solver.ERK_EDGE_TABLE
    )
    assert audit.feedback_tolerance <= solver.FEEDBACK_RESIDUAL_LIMIT
    assert audit.failed_checks() == ()
    assert audit.digest == solver.frozen_structure_audit().digest
    assert audit.digest == solver.verify_erk_structure().digest
    payload = audit.to_dict()
    assert payload["ok"] is True
    assert payload["digest"] == audit.digest


def test_structure_audit_matches_the_frozen_o2_erk_module() -> None:
    module_edges = {(edge.source, edge.target, edge.sign) for edge in graph.ERK_MODULE.edges}
    assert module_edges == set(solver.ERK_EDGE_SIGNS)
    assert len(graph.ERK_MODULE.nodes) == len(solver.ERK_NODE_IDS) == 6
    assert {node.node_id for node in graph.ERK_MODULE.nodes} == set(solver.ERK_NODE_IDS)
    target_eligible = {
        node.node_id for node in graph.ERK_MODULE.nodes if node.drug_target_eligible
    }
    assert target_eligible == set(solver.TARGET_NODES)


def test_structure_audit_refuses_a_different_module() -> None:
    with pytest.raises(ContractError) as info:
        solver.verify_erk_structure(graph.PI3K_MODULE)
    assert info.value.report.errors[0].code == "E-EVIDENCE-001"


def test_structure_audit_refuses_a_flipped_feedback_sign() -> None:
    flipped = tuple(
        (source, target, -sign if (source, target) == ("DUSP6", "ERK") else sign)
        for source, target, sign in solver.ERK_EDGE_SIGNS
    )
    with pytest.raises(ContractError) as info:
        solver.verify_erk_structure(sign_table=flipped)
    assert info.value.report.errors[0].code == "E-EVIDENCE-001"


def test_structure_audit_refuses_a_looser_feedback_tolerance() -> None:
    original = graph.ERK_MODULE.feedback_solutions[0]
    loose = replace(graph.ERK_MODULE, feedback_solutions=(replace(original, tolerance=1e-3),))
    with pytest.raises(ContractError) as info:
        solver.verify_erk_structure(loose)
    assert info.value.report.errors[0].code == "E-EVIDENCE-001"


def test_solver_refuses_a_non_closed_module() -> None:
    with pytest.raises(ContractError):
        solver.solve_erk_steady_state(_cell(), module=graph.PI3K_MODULE)


# ---------------------------------------------------------------------------
# Analytic steady state and feedback residual


def test_analytic_vehicle_steady_state_matches_the_declared_equations() -> None:
    result = solver.solve_erk_steady_state(_cell(egfr_activity=0.5))
    assert result.feedback_residual <= solver.FEEDBACK_RESIDUAL_LIMIT
    assert result.feedback_residual <= solver.DEFAULT_CONFIG.feedback_tolerance
    # EGFR = 0.5 -> RAS = 0.5 -> RAF = 0.5 -> MEK = 0.5; ERK + DUSP6 = 0.5.
    assert result.activity("EGFR") == pytest.approx(0.5, abs=0.0)
    assert result.activity("RAS_GTP") == pytest.approx(0.5, abs=0.0)
    assert result.activity("RAF") == pytest.approx(0.5, abs=0.0)
    assert result.activity("MEK") == pytest.approx(0.5, abs=0.0)
    assert result.activity("ERK") == pytest.approx(0.25, abs=1e-12)
    assert result.activity("DUSP6") == pytest.approx(0.25, abs=1e-12)
    assert result.readout_value == result.activity("ERK")
    assert result.readout_id == solver.ERK_READOUT_ID
    assert result.readout_node == solver.ERK_READOUT_NODE
    assert result.solution_branches == 1
    assert result.occupancy == 0.0
    assert result.drug_factor == 1.0


def test_feedback_tolerance_contract_is_at_most_1e9() -> None:
    assert solver.FEEDBACK_RESIDUAL_LIMIT == 1e-9
    assert solver.DEFAULT_CONFIG.feedback_tolerance <= solver.FEEDBACK_RESIDUAL_LIMIT
    with pytest.raises(ContractError):
        solver.ERKSolverConfig(feedback_tolerance=1e-8)
    with pytest.raises(ContractError):
        solver.ERKSolverConfig(feedback_tolerance=1e-10, solution_width=1e-9)


def test_solver_is_bitwise_deterministic() -> None:
    first = solver.solve_erk_steady_state(_cell(egfr_activity=0.37), drug=_raf_drug(0.4))
    second = solver.solve_erk_steady_state(_cell(egfr_activity=0.37), drug=_raf_drug(0.4))
    assert dict(first.node_activities) == dict(second.node_activities)
    assert first.digest == second.digest
    assert first.to_dict() == second.to_dict()
    assert first.feedback_residual <= solver.FEEDBACK_RESIDUAL_LIMIT


# ---------------------------------------------------------------------------
# Node-level clamps (the shared-scalar regression)


def test_mek_inhibitor_never_moves_the_raf_node() -> None:
    state = _cell(egfr_activity=0.6, kras_activity=0.1, map2k1_expression_activity=0.1)
    vehicle = solver.solve_erk_steady_state(state)
    inhibited = solver.solve_erk_steady_state(state, drug=_mek_drug(1.0, e=1.0, k=1.0))
    for node_id in ("EGFR", "RAS_GTP", "RAF"):
        assert inhibited.activity(node_id) == vehicle.activity(node_id)
    assert inhibited.activity("MEK") < vehicle.activity("MEK")
    assert inhibited.activity("ERK") < vehicle.activity("ERK")


def test_raf_inhibitor_never_moves_upstream_nodes_and_clamps_raf() -> None:
    state = _cell(egfr_activity=0.6, kras_activity=0.1, map2k1_expression_activity=0.1)
    vehicle = solver.solve_erk_steady_state(state)
    inhibited = solver.solve_erk_steady_state(state, drug=_raf_drug(1.0, e=1.0, k=1.0))
    for node_id in ("EGFR", "RAS_GTP"):
        assert inhibited.activity(node_id) == vehicle.activity(node_id)
    assert inhibited.activity("RAF") < vehicle.activity("RAF")
    assert inhibited.activity("MEK") < vehicle.activity("MEK")
    assert inhibited.activity("ERK") < vehicle.activity("ERK")


def test_full_raf_clamp_collapses_the_cascade() -> None:
    vehicle = solver.solve_erk_steady_state(_cell(egfr_activity=1.0))
    inhibited = solver.solve_erk_steady_state(
        _cell(egfr_activity=1.0), drug=_raf_drug(1e6, e=1.0, k=1e-6)
    )
    assert inhibited.occupancy > 1.0 - 1e-9
    assert inhibited.drug_factor < 1e-8
    for node_id in ("RAF", "MEK", "ERK", "DUSP6"):
        assert inhibited.activity(node_id) < 1e-7
    assert inhibited.activity("RAF") < vehicle.activity("RAF")
    assert inhibited.feedback_residual <= solver.FEEDBACK_RESIDUAL_LIMIT


def test_full_mek_clamp_zeroes_mek_and_erk_but_not_raf() -> None:
    vehicle = solver.solve_erk_steady_state(_cell(egfr_activity=1.0))
    inhibited = solver.solve_erk_steady_state(
        _cell(egfr_activity=1.0), drug=_mek_drug(1e6, e=1.0, k=1e-6)
    )
    assert inhibited.activity("MEK") < 1e-9
    assert inhibited.activity("ERK") < 1e-9
    assert inhibited.activity("RAF") == vehicle.activity("RAF")


def test_dimer_background_survives_full_monomer_saturation() -> None:
    state = _cell(egfr_activity=1.0)
    full = _raf_drug(1e6, e=1.0, k=1e-6)
    no_background = solver.solve_erk_steady_state(state, drug=full)
    background = solver.solve_erk_steady_state(
        state, scales=solver.ERKNodeScales(raf_dimer_background=0.3), drug=full
    )
    assert no_background.activity("RAF") < 1e-7
    assert background.activity("RAF") == pytest.approx(0.3, abs=1e-6)
    assert background.activity("ERK") > no_background.activity("ERK")
    # At a saturating dose the background is exactly the declared fraction.
    assert background.occupancy > 1.0 - 1e-9


def test_dimer_background_is_identity_when_raftarget_drug_is_absent() -> None:
    scales = solver.ERKNodeScales(raf_dimer_background=0.3)
    baseline = solver.solve_erk_steady_state(_cell())
    shifted = solver.solve_erk_steady_state(_cell(), scales=scales)
    assert dict(baseline.node_activities) == dict(shifted.node_activities)


# ---------------------------------------------------------------------------
# Zero dose and occupancy / factor


def test_zero_dose_is_the_exact_vehicle_identity() -> None:
    state = _cell(egfr_activity=0.42, mapk1_expression_activity=0.05)
    vehicle = solver.solve_erk_steady_state(state)
    zero = solver.solve_erk_steady_state(state, drug=_raf_drug(0.0))
    assert zero.occupancy == 0.0
    assert zero.drug_factor == 1.0
    assert dict(zero.node_activities) == dict(vehicle.node_activities)
    assert zero.feedback_residual <= solver.FEEDBACK_RESIDUAL_LIMIT
    response = solver.erk_dose_response_delta(
        state, target_node="RAF", e_max=1.0, k_uM=1.0, dose_uM=0.0, amplitude=3.0
    )
    assert response.delta == 0.0
    assert dict(response.exposed.node_activities) == dict(response.vehicle.node_activities)


def test_occupancy_formula_is_exact() -> None:
    assert solver.erk_occupancy(0.0, k_uM=2.0) == 0.0
    assert solver.erk_occupancy(2.0, k_uM=2.0) == pytest.approx(0.5, abs=1e-15)
    assert solver.erk_occupancy(6.0, k_uM=2.0) == pytest.approx(0.75, abs=1e-15)
    values = [solver.erk_occupancy(dose, k_uM=1.0) for dose in (0.0, 0.1, 1.0, 10.0)]
    assert values == sorted(values)
    assert all(0.0 <= value <= 1.0 for value in values)
    with pytest.raises(ContractError):
        solver.erk_occupancy(1.0, k_uM=1.0, hill_exponent=2.0)
    with pytest.raises(ContractError):
        solver.erk_occupancy(-1.0, k_uM=1.0)
    with pytest.raises(ContractError):
        solver.erk_occupancy(1.0, k_uM=0.0)


def test_drug_factor_is_one_minus_e_times_q() -> None:
    assert solver.erk_drug_factor(1.0, 0.0) == 1.0
    assert solver.erk_drug_factor(1.0, 1.0) == 0.0
    assert solver.erk_drug_factor(0.5, 0.4) == pytest.approx(0.8, abs=1e-15)
    with pytest.raises(ContractError):
        solver.erk_drug_factor(0.0, 0.5)
    with pytest.raises(ContractError):
        solver.erk_drug_factor(1.1, 0.5)
    with pytest.raises(ContractError):
        solver.erk_drug_factor(1.0, 1.5)


def test_drug_declaration_validates_target_e_and_k() -> None:
    with pytest.raises(ContractError):
        solver.ERKDrug("d", "ERK", 1.0, 1.0, 1.0)
    with pytest.raises(ContractError):
        solver.ERKDrug("d", "RAF", 0.0, 1.0, 1.0)
    with pytest.raises(ContractError):
        solver.ERKDrug("d", "RAF", 1.0, 0.0, 1.0)
    with pytest.raises(ContractError):
        solver.ERKDrug("d", "RAF", 1.0, 1.0, -1.0)
    with pytest.raises(ContractError):
        solver.ERKDrug("d", "RAF", 1.0, 1.0, 1.0, hill_exponent=2.0)


# ---------------------------------------------------------------------------
# Structural edge / expression tests


def test_zeroed_edge_cuts_the_cascade_without_moving_upstream() -> None:
    state = _cell(egfr_activity=1.0, braf_hotspot_activity=0.2)
    baseline = solver.solve_erk_steady_state(state)
    cut = solver.solve_erk_steady_state(
        state, scales=solver.ERKNodeScales(ras_activates_raf=0.0)
    )
    assert cut.activity("EGFR") == baseline.activity("EGFR")
    assert cut.activity("RAS_GTP") == baseline.activity("RAS_GTP")
    assert cut.activity("RAF") == pytest.approx(0.2, abs=1e-12)
    assert cut.activity("MEK") == cut.activity("RAF")
    # A cut MEK -> ERK edge removes the ERK drive entirely.
    no_erk = solver.solve_erk_steady_state(
        _cell(egfr_activity=1.0), scales=solver.ERKNodeScales(mek_activates_erk=0.0)
    )
    assert no_erk.activity("MEK") > 0.0
    assert no_erk.activity("ERK") == 0.0
    assert no_erk.activity("DUSP6") == 0.0


def test_braf_expression_has_declared_zero_coefficient() -> None:
    without = solver.solve_erk_steady_state(_cell(egfr_activity=0.3))
    with_expression = solver.solve_erk_steady_state(
        _cell(egfr_activity=0.3, braf_expression_activity=1.0)
    )
    assert dict(without.node_activities) == dict(with_expression.node_activities)


def test_negative_or_out_of_bounds_scales_are_refused() -> None:
    with pytest.raises(ContractError):
        solver.ERKNodeScales(ras_activates_raf=-0.1)
    with pytest.raises(ContractError):
        solver.ERKNodeScales(raf_dimer_background=1.5)
    with pytest.raises(ContractError):
        solver.ERKNodeScales(dusp6_inhibits_erk=11.0)


def test_feedback_gain_is_the_registry_parameter() -> None:
    parameter = registry.PARAMETER_MAP[solver.FEEDBACK_PARAMETER_ID]
    assert parameter.status == "fit"
    assert parameter.owner.endswith("DUSP6_INHIBITS_ERK")
    assert parameter.bounds == (0.0, 10.0)
    scales = solver.ERKNodeScales()
    assert scales.dusp6_inhibits_erk == 1.0
    low = solver.solve_erk_steady_state(
        _cell(), scales=solver.ERKNodeScales(dusp6_inhibits_erk=0.0)
    )
    high = solver.solve_erk_steady_state(
        _cell(), scales=solver.ERKNodeScales(dusp6_inhibits_erk=2.0)
    )
    # Stronger negative feedback lowers the ERK node and therefore DUSP6.
    assert high.activity("DUSP6") <= low.activity("DUSP6")
    assert high.activity("ERK") <= low.activity("ERK")


# ---------------------------------------------------------------------------
# Readout link


def test_readout_delta_scales_with_the_shared_amplitude() -> None:
    state = _cell(egfr_activity=0.5)
    response = solver.erk_dose_response_delta(
        state, target_node="MEK", e_max=1.0, k_uM=1.0, dose_uM=1.0, amplitude=2.0
    )
    assert response.delta == pytest.approx(
        2.0 * (response.exposed.readout_value - response.vehicle.readout_value),
        abs=1e-15,
    )
    assert response.delta < 0.0
    amplitude_one = solver.erk_dose_response_delta(
        state, target_node="MEK", e_max=1.0, k_uM=1.0, dose_uM=1.0, amplitude=1.0
    )
    assert response.delta == pytest.approx(2.0 * amplitude_one.delta, abs=1e-15)
    zero_gain = solver.erk_dose_response_delta(
        state, target_node="MEK", e_max=1.0, k_uM=1.0, dose_uM=1.0, amplitude=0.0
    )
    assert zero_gain.delta == 0.0


def test_readout_delta_refuses_mismatched_contexts() -> None:
    state = _cell()
    vehicle = solver.solve_erk_steady_state(state)
    exposed = solver.solve_erk_steady_state(state, drug=_mek_drug(1.0))
    with pytest.raises(ContractError):
        solver.erk_readout_delta(
            solver.solve_erk_steady_state(_cell(egfr_activity=0.4)),
            vehicle,
            amplitude=1.0,
        )
    shifted_vehicle = solver.solve_erk_steady_state(
        state, scales=solver.ERKNodeScales(raf_dimer_background=0.2)
    )
    with pytest.raises(ContractError):
        solver.erk_readout_delta(exposed, shifted_vehicle, amplitude=1.0)
    with pytest.raises(ContractError):
        solver.erk_readout_delta(exposed, exposed, amplitude=1.0)
    with pytest.raises(ContractError):
        solver.erk_readout_delta(exposed, vehicle, amplitude=-1.0)


def test_result_payload_is_json_safe_and_complete() -> None:
    result = solver.solve_erk_steady_state(
        _cell(egfr_activity=0.4), drug=_raf_drug(0.3, e=0.8)
    )
    payload = result.to_dict()
    text = json.dumps(payload, sort_keys=True)
    assert '"EGFR"' in text and '"DUSP6"' in text
    assert payload["readout_id"] == "erk_proliferation_drive"
    assert tuple(payload["node_activities"]) == solver.ERK_NODE_IDS
    assert result.digest == payload["digest"]
    assert solver.RESULT_SCHEMA == payload["schema"]


# ---------------------------------------------------------------------------
# Generic fixed-point refusal behaviour


def test_fixed_point_returns_the_unique_root() -> None:
    root = solver.solve_bracketed_fixed_point(lambda x: x - 0.4)
    assert root == pytest.approx(0.4, abs=1e-10)


def test_fixed_point_refuses_no_solution() -> None:
    with pytest.raises(ContractError) as info:
        solver.solve_bracketed_fixed_point(lambda x: 1.0 + x)
    assert info.value.report.errors[0].code == "E-STATE-001"


def test_fixed_point_refuses_multiple_solutions() -> None:
    with pytest.raises(ContractError) as info:
        solver.solve_bracketed_fixed_point(lambda x: (x - 0.25) * (x - 0.75))
    assert info.value.report.errors[0].code == "E-BRANCH-001"


def test_fixed_point_refuses_non_convergence() -> None:
    with pytest.raises(ContractError) as info:
        solver.solve_bracketed_fixed_point(
            lambda x: 1e12 * (x - 0.3),
            tolerance=1e-10,
            solution_width=1e-14,
            max_iterations=200,
        )
    assert info.value.report.errors[0].code == "E-APPROX-001"


def test_fixed_point_rejects_malformed_bounds_and_scans() -> None:
    with pytest.raises(ContractError):
        solver.solve_bracketed_fixed_point(lambda x: x, lower=1.0, upper=0.0)
    with pytest.raises(ContractError):
        solver.solve_bracketed_fixed_point(lambda x: x, scan_points=4)
    with pytest.raises(ContractError):
        solver.solve_bracketed_fixed_point("not-callable")  # type: ignore[arg-type]


def test_cell_state_rejects_out_of_range_drives() -> None:
    with pytest.raises(ContractError):
        solver.ERKCellState(egfr_activity=1.5)
    with pytest.raises(ContractError):
        solver.ERKCellState(egfr_activity=0.5, mapk1_expression_activity=-0.1)
    with pytest.raises(ContractError):
        solver.ERKCellState(egfr_activity=float("nan"))


def test_dose_response_refuses_an_unknown_target_node() -> None:
    with pytest.raises(ContractError):
        solver.erk_dose_response_delta(
            _cell(),
            target_node="ERK",
            e_max=1.0,
            k_uM=1.0,
            dose_uM=1.0,
            amplitude=1.0,
        )


# ---------------------------------------------------------------------------
# Offline boundary


def test_module_imports_no_network_package() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & FORBIDDEN_NETWORK_MODULES


def test_solver_works_with_sockets_disabled() -> None:
    with mock.patch.object(socket, "socket", side_effect=AssertionError("network used")):
        result = solver.solve_erk_steady_state(_cell(), drug=_mek_drug(0.5))
    assert result.feedback_residual <= solver.FEEDBACK_RESIDUAL_LIMIT
    assert result.digest
