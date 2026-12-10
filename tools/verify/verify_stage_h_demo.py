#!/usr/bin/env python3
"""Offline, deterministic verifier for the Stage H-3b executable demo (Stage H-5).

The Stage H-3b demo (:func:`cytoweave.stage_h_pathway.run_stage_h_demo`) executes
the reviewed human HK -> GPI -> PFK cytosol slice only after the byte-pinned
Stage H-2 structure and the independent Stage H-3a *declared-synthetic* kinetic
overlay have been bound by exact reaction identity.  This verifier re-runs that
chain without any network access and checks, in the design order of
``docs/design/stage-h-executable-pathways.md`` sections 6, 7, 8 and 10.6:

* **schema** -- the frozen report has the declared version, state/channel order,
  state units, solver/backend identity, buffer closures, boundary ports, unit
  projection and evidence-only regulation ledger;
* **source drift** -- the committed manifest, Reactome, Rhea and regulation
  snapshot bytes still match the reviewed SHA-256 pins (the same pins as
  ``tools/verify/verify_stage_h_fixtures.py``);
* **overlay binding** -- the one reviewed overlay is the only overlay that
  builds a model, and a missing or tampered overlay is rejected with
  ``E-OVERLAY-001`` instead of being silently simulated;
* **conservation** -- the exact structural certificate ``L^T N = 0`` with
  ``L = (1, 1, 1, 1)`` over the *internal* reaction matrix, re-derived here from
  the model, plus the declared numerical hexose residual and ODE right-hand-side
  residual within the preregistered tolerances;
* **replay** -- two independent runs produce identical digests and state arrays;
* **claim boundary** -- ``structure_ready`` / ``module_ready`` /
  ``simulate_ready`` are true only for the declared overlay,
  ``fit_ready`` / ``identify_ready`` stay false, G4 stays ``NO_GO``, and the
  demo never claims measured kinetics, real flux, real data or identification.

Exit codes distinguish failure classes (as required by the design):

    0  pass
    1  schema / report-shape failure
    2  source drift (fixture bytes, release or pinned overlay digest)
    3  overlay binding failure (missing/tampered overlay accepted or bound)
    4  conservation failure (exact certificate or numerical residual)
    5  claim violation (readiness, G4, measured/real-data/identification claim)
    6  determinism / replay failure

The JSON report is written with ``--json`` and a human-readable Markdown report
with ``--markdown``.  With no arguments the tool runs against the committed
fixture and prints a summary plus the JSON payload; it remains fully offline and
deterministic (no timestamps, no network, no real-data binding, no fit).

Run from the repository root:

    PYTHONPATH=src python3 tools/verify/verify_stage_h_demo.py
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import numpy as np

from cytoweave.errors import ContractError
from cytoweave.reaction import state_change_matrix
from cytoweave.stage_h_overlay import (
    BUFFER_PARAMETER_IDS,
    FIXTURE_OVERLAY_DIGEST,
    STAGE_H_EXECUTABLE_REACTIONS,
    STAGE_H_STATE_IDS as OVERLAY_STATE_IDS,
    load_overlay,
)
from cytoweave.stage_h_pathway import (
    STAGE_H_BOUNDARY_SINK_ID,
    STAGE_H_BOUNDARY_SOURCE_ID,
    STAGE_H_CONSERVATION_RESIDUAL_TOLERANCE,
    STAGE_H_CONSERVATION_VECTOR,
    STAGE_H_DECLARED_CLAIMS,
    STAGE_H_DEFAULT_INITIAL,
    STAGE_H_DEFAULT_J_GLUCOSE_IN,
    STAGE_H_DEFAULT_K_SINK,
    STAGE_H_DEFAULT_OUTPUT_SLICES,
    STAGE_H_DISABLED_CLAIMS,
    STAGE_H_EXECUTABLE_PROPENSITY_UNIT,
    STAGE_H_G4_DECISION,
    STAGE_H_INTERNAL_CHANNEL_IDS,
    STAGE_H_REFERENCE_CONCENTRATION,
    STAGE_H_RELEASE,
    STAGE_H_RHEA_RELEASE,
    STAGE_H_RHS_RESIDUAL_TOLERANCE,
    STAGE_H_SLICE_ID,
    STAGE_H_STATE_IDS,
    default_stage_h_fixture_dir,
    run_stage_h_demo,
)


ROOT = Path(__file__).resolve().parents[2]
MODULE_SOURCES = (
    ROOT / "src" / "cytoweave" / "stage_h_pathway.py",
    ROOT / "src" / "cytoweave" / "stage_h_overlay.py",
)

#: Independently pinned fixture bytes.  These are the same reviewed SHA-256
#: values locked by ``tools/verify/verify_stage_h_fixtures.py``; a fixture
#: rebuild is a maintainer action that must update both tools in one commit.
PINNED_FIXTURE_SHA256 = {
    "snapshot.json": "a82dfa7df8136beb8b7a15a15aaf82a51ed865bb81b8ebc855bca6d969b3c9c4",
    "reactome_snapshot.json": "d2c940710664ae80f64639062ac5fc722d5abbcd577bde1da8a4d291579b3be8",
    "rhea_snapshot.json": "f24681d71a37705413bd2c3f5ab2c5458068aa8272f508fe37026af187a730f4",
    "regulation_evidence.json": "9b921dd3da7c48ad37e113e6155e759793d75876266dcd1aa1ef29085790dd1d",
}

#: The exact declared synthetic overlay digest (H-3b pin, derived not raw-byte).
PINNED_OVERLAY_DIGEST = FIXTURE_OVERLAY_DIGEST

#: Exact internal stoichiometry of the reduced slice (H-3b declaration).
PINNED_INTERNAL_MATRIX = ((-1, 0, 0), (1, -1, 0), (0, 1, -1), (0, 0, 1))
PINNED_CONSERVATION_VECTOR = (1, 1, 1, 1)
PINNED_CONSERVATION_TOLERANCE = 1e-8
PINNED_RHS_TOLERANCE = 1e-9

#: Module names that would mean the demo reached network, real data or fitting.
FORBIDDEN_IMPORT_ROOTS = frozenset({
    "aiohttp", "ftplib", "http", "httpx", "requests", "socket", "urllib", "urllib3",
})
FORBIDDEN_CYTOWEAVE_IMPORTS = frozenset({
    "data", "inference", "intensity_data", "intensity_source", "observation",
    "real_joint_omics", "transcriptome_source",
})

#: Forbidden claim phrases for the *declared* (enabled) claim list.
FORBIDDEN_CLAIM_PHRASES = (
    "measured kinetics",
    "measured parameter",
    "fitted parameter",
    "identified parameter",
    "real flux",
    "absolute concentration",
    "complete glycolysis",
    "g4 integration",
)

EXIT_CODES = {
    "schema": 1,
    "source": 2,
    "overlay": 3,
    "conservation": 4,
    "claim": 5,
    "replay": 6,
}
EXIT_ORDER = ("schema", "source", "overlay", "conservation", "claim", "replay")


class Report:
    """Collect machine-readable checks and failure classes."""

    def __init__(self) -> None:
        self.checks = 0
        self.failures: list[dict[str, str]] = []

    def check(
        self,
        category: str,
        check_id: str,
        condition: bool,
        detail: str = "",
        *,
        path: str = "",
    ) -> bool:
        self.checks += 1
        if condition:
            print(f"PASS [{category}] {check_id}")
            return True
        entry = {
            "category": category,
            "code": check_id,
            "path": path or check_id,
            "detail": detail,
        }
        self.failures.append(entry)
        print(f"FAIL [{category}] {check_id}{(': ' + detail) if detail else ''}")
        return False

    @property
    def ok(self) -> bool:
        return not self.failures

    def exit_code(self) -> int:
        for category in EXIT_ORDER:
            if any(failure["category"] == category for failure in self.failures):
                return EXIT_CODES[category]
        return 0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _contract_codes(error: ContractError) -> list[str]:
    return sorted({item.code for item in error.report.errors})


def _as_jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _as_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, bool) or value is None or isinstance(value, (int, float, str)):
        return value
    return str(value)


# ---------------------------------------------------------------------------
# Source drift


def check_source_pins(report: Report, fixture: Path) -> dict[str, str]:
    if not fixture.is_dir():
        return {}
    digests = {
        name: _sha256(fixture / name)
        for name in PINNED_FIXTURE_SHA256
        if (fixture / name).is_file()
    }
    for name, expected in PINNED_FIXTURE_SHA256.items():
        actual = digests.get(name, "")
        report.check(
            "source", f"H5-SOURCE-{name}", actual == expected, f"sha256 {actual} != pin {expected}",
            path=f"fixture/{name}",
        )
    report.check(
        "source", "H5-SOURCE-002", (fixture / "kinetic_overlay.json").is_file(),
        "the declared kinetic overlay is absent", path="fixture/kinetic_overlay.json",
    )
    return digests


# ---------------------------------------------------------------------------
# Report schema


def check_report_schema(report: Report, demo: Any) -> None:
    result = demo.result
    payload = demo.report
    report.check(
        "schema", "H5-SCHEMA-001", payload.report_version == "cytoweave.stage_h.demo_report/v1",
        payload.report_version, path="/report/report_version",
    )
    report.check(
        "schema", "H5-SCHEMA-002",
        payload.fixture_name == "stage_h_human_glycolysis" and payload.slice_id == STAGE_H_SLICE_ID,
        f"{payload.fixture_name} / {payload.slice_id}", path="/report/fixture",
    )
    report.check(
        "schema", "H5-SCHEMA-003",
        payload.reactome_release == STAGE_H_RELEASE and payload.rhea_release == STAGE_H_RHEA_RELEASE,
        f"{payload.reactome_release} / {payload.rhea_release}", path="/report/release",
    )
    report.check(
        "schema", "H5-SCHEMA-004", payload.backend == "ODE", payload.backend, path="/report/backend",
    )
    report.check(
        "schema", "H5-SCHEMA-005", tuple(payload.state_order) == STAGE_H_STATE_IDS,
        repr(payload.state_order), path="/report/state_order",
    )
    report.check(
        "schema", "H5-SCHEMA-006", tuple(payload.state_units) == ("mM",) * 4,
        repr(payload.state_units), path="/report/state_units",
    )
    report.check(
        "schema", "H5-SCHEMA-007",
        tuple(payload.internal_channel_order) == STAGE_H_INTERNAL_CHANNEL_IDS,
        repr(payload.internal_channel_order), path="/report/internal_channel_order",
    )
    report.check(
        "schema", "H5-SCHEMA-008",
        tuple(payload.boundary_channel_order)
        == (STAGE_H_BOUNDARY_SOURCE_ID, STAGE_H_BOUNDARY_SINK_ID),
        repr(payload.boundary_channel_order), path="/report/boundary_channel_order",
    )
    expected_channels = STAGE_H_INTERNAL_CHANNEL_IDS + (
        STAGE_H_BOUNDARY_SOURCE_ID, STAGE_H_BOUNDARY_SINK_ID,
    )
    report.check(
        "schema", "H5-SCHEMA-009",
        tuple(payload.channel_order) == expected_channels
        and tuple(payload.channel_order) == tuple(demo.model.channel_order),
        repr(payload.channel_order), path="/report/channel_order",
    )
    report.check(
        "schema", "H5-SCHEMA-010",
        payload.trajectory_points == STAGE_H_DEFAULT_OUTPUT_SLICES
        and np.asarray(result.states).shape == (STAGE_H_DEFAULT_OUTPUT_SLICES, 4),
        f"{payload.trajectory_points} / {np.asarray(result.states).shape}",
        path="/report/trajectory_points",
    )
    report.check(
        "schema", "H5-SCHEMA-011",
        set(payload.solver) == {"method", "rtol", "atol", "max_step"}
        and isinstance(payload.solver["method"], str)
        and float(payload.solver["rtol"]) > 0 and float(payload.solver["atol"]) > 0,
        repr(dict(payload.solver)), path="/report/solver",
    )
    report.check(
        "schema", "H5-SCHEMA-012",
        tuple(payload.approximation_ids) == ("stage-h-buffer-closure", "stage-h-boundary-closure"),
        repr(payload.approximation_ids), path="/report/approximations",
    )

    # Parameter bindings: exactly the overlay parameters, every buffer, and the
    # two declared boundary owners; nothing implicit and nothing missing.
    declared_overlay = demo.overlay
    expected_parameters = {parameter.id for parameter in declared_overlay.parameters}
    expected_parameters |= set(BUFFER_PARAMETER_IDS)
    expected_parameters |= {"j_glucose_in", "k_sink"}
    bindings = dict(payload.parameter_bindings)
    report.check(
        "schema", "H5-SCHEMA-013", set(bindings) == expected_parameters,
        f"missing={sorted(expected_parameters - set(bindings))} "
        f"unexpected={sorted(set(bindings) - expected_parameters)}",
        path="/report/parameter_bindings",
    )
    for parameter in declared_overlay.parameters:
        if parameter.id in bindings:
            report.check(
                "schema", f"H5-SCHEMA-014-{parameter.id}",
                float(bindings[parameter.id]) == float(parameter.value),
                f"{bindings[parameter.id]} != {parameter.value}",
                path=f"/report/parameter_bindings/{parameter.id}",
            )
    report.check(
        "schema", "H5-SCHEMA-015",
        float(bindings["j_glucose_in"]) == STAGE_H_DEFAULT_J_GLUCOSE_IN
        and float(bindings["k_sink"]) == STAGE_H_DEFAULT_K_SINK,
        f"{bindings.get('j_glucose_in')} / {bindings.get('k_sink')}",
        path="/report/parameter_bindings",
    )

    # Buffers are fixed parameters, never dynamic states; the boundary ports are
    # explicit owners outside the conserved claim.
    closures = {closure.parameter_id: closure for closure in payload.buffer_closures}
    report.check(
        "schema", "H5-SCHEMA-016",
        tuple(closures) == BUFFER_PARAMETER_IDS and len(payload.buffer_closures) == 4,
        repr(tuple(closures)), path="/report/buffer_closures",
    )
    for parameter_id, closure in closures.items():
        report.check(
            "schema", f"H5-SCHEMA-017-{parameter_id}",
            closure.fixed is True and closure.dynamic_state is False
            and closure.parameter_id not in payload.state_order
            and closure.approximation_id == "stage-h-buffer-closure"
            and closure.level == float(bindings[parameter_id]),
            f"fixed={closure.fixed} dynamic={closure.dynamic_state} level={closure.level}",
            path=f"/report/buffer_closures/{parameter_id}",
        )
    boundaries = {item.channel_id: item for item in payload.boundary_declarations}
    report.check(
        "schema", "H5-SCHEMA-018",
        tuple(boundaries) == (STAGE_H_BOUNDARY_SOURCE_ID, STAGE_H_BOUNDARY_SINK_ID),
        repr(tuple(boundaries)), path="/report/boundary_declarations",
    )
    source = boundaries.get(STAGE_H_BOUNDARY_SOURCE_ID)
    sink = boundaries.get(STAGE_H_BOUNDARY_SINK_ID)
    report.check(
        "schema", "H5-SCHEMA-019",
        source is not None and source.kind == "source" and source.state == "Glc"
        and source.parameter_id == "j_glucose_in" and source.unit == "mM/s"
        and source.rate_law == "j_glucose_in" and source.observed_data is False
        and source.excluded_from_conserved_claim is True,
        repr(source), path=f"/report/boundary_declarations/{STAGE_H_BOUNDARY_SOURCE_ID}",
    )
    report.check(
        "schema", "H5-SCHEMA-020",
        sink is not None and sink.kind == "sink" and sink.state == "F16BP"
        and sink.parameter_id == "k_sink" and sink.unit == "1/s"
        and sink.rate_law == "k_sink * F16BP" and sink.observed_data is False
        and sink.excluded_from_conserved_claim is True,
        repr(sink), path=f"/report/boundary_declarations/{STAGE_H_BOUNDARY_SINK_ID}",
    )
    report.check(
        "schema", "H5-SCHEMA-021",
        all(channel not in payload.state_order for channel in payload.boundary_channel_order),
        repr(payload.boundary_channel_order), path="/report/boundary_channel_order",
    )

    # The one deliberately projected unit label is reported, never silent.
    projection = {key: dict(value) for key, value in payload.unit_projection.items()}
    report.check(
        "schema", "H5-SCHEMA-022",
        tuple(sorted(projection)) == tuple(sorted(STAGE_H_INTERNAL_CHANNEL_IDS)),
        repr(sorted(projection)), path="/report/unit_projection",
    )
    for channel_id, entry in projection.items():
        report.check(
            "schema", f"H5-SCHEMA-023-{channel_id}",
            entry.get("overlay_output_unit") == "mM/s"
            and entry.get("executable_propensity_unit") == STAGE_H_EXECUTABLE_PROPENSITY_UNIT
            and entry.get("reference_concentration") == STAGE_H_REFERENCE_CONCENTRATION
            and float(entry.get("numeric_scale", -1.0)) == 1.0,
            repr(entry), path=f"/report/unit_projection/{channel_id}",
        )
    report.check(
        "schema", "H5-SCHEMA-024",
        str(declared_overlay.rate_unit) == "mM/s" and declared_overlay.variable_unit == "mM"
        and declared_overlay.time_unit == "s"
        and tuple(declared_overlay.state_ids) == STAGE_H_STATE_IDS
        == tuple(OVERLAY_STATE_IDS),
        f"{declared_overlay.rate_unit} / {declared_overlay.variable_unit} / {declared_overlay.time_unit}",
        path="/overlay/units",
    )


def check_structure_evidence(report: Report, demo: Any) -> None:
    evidence = demo.report.structure_evidence
    report.check(
        "schema", "H5-SCHEMA-030",
        evidence["pinned_reactome_record_count"] == 4
        and evidence["reactome_records_read"] == 3
        and evidence["reactome_records_adapted"] == 3
        and evidence["reactome_records_evidence_only"] == 1,
        repr({key: evidence[key] for key in (
            "pinned_reactome_record_count", "reactome_records_read",
            "reactome_records_adapted", "reactome_records_evidence_only",
        )}),
        path="/report/structure_evidence",
    )
    report.check(
        "schema", "H5-SCHEMA-031",
        len(evidence["rhea_cross_evidence"]) == 3 and len(evidence["rhea_evidence_only"]) == 1,
        f"cross={len(evidence['rhea_cross_evidence'])} "
        f"evidence_only={len(evidence['rhea_evidence_only'])}",
        path="/report/structure_evidence/rhea",
    )
    entries = evidence["entity_map_entries"]
    report.check(
        "schema", "H5-SCHEMA-032",
        len(entries) == 6 and {entry["canonical_id"] for entry in entries}
        == {"Glc", "G6P", "F6P", "F16BP", "ATP", "ADP"}
        and all(entry["relation"] == "exact" for entry in entries),
        repr(sorted(entry["canonical_id"] for entry in entries)),
        path="/report/structure_evidence/entity_map_entries",
    )
    report.check(
        "schema", "H5-SCHEMA-033",
        evidence["buffered_participants"] == {"R-ALL-70106": "H+"}
        and tuple(evidence["unmapped_canonical_pools"]) == ("AMP", "Pi"),
        f"buffered={evidence['buffered_participants']} "
        f"unmapped={evidence['unmapped_canonical_pools']}",
        path="/report/structure_evidence/buffered_participants",
    )
    edges = demo.structure.regulation_edges
    report.check(
        "schema", "H5-SCHEMA-034",
        len(edges) == 4 and tuple(sorted(evidence["regulation_edge_ids"]))
        == tuple(sorted(edge["edge_id"] for edge in edges)),
        repr(evidence["regulation_edge_ids"]),
        path="/report/structure_evidence/regulation_edge_ids",
    )
    report.check(
        "schema", "H5-SCHEMA-035",
        all(edge["executable_rate_law"] is False
            and edge["kinetic_parameters"] == "absent"
            and edge["review_status"].startswith("curated_evidence_only")
            for edge in edges),
        "a regulation edge claims an executable rate law",
        path="/structure/regulation_edges",
    )
    report.check(
        "schema", "H5-SCHEMA-036",
        all(edge["evidence_pmids"] for edge in edges),
        "a regulation edge lacks citation metadata",
        path="/structure/regulation_edges",
    )


# ---------------------------------------------------------------------------
# Readiness and claim boundary


def check_readiness(report: Report, demo: Any) -> None:
    payload = demo.report
    readiness = dict(payload.readiness)
    required_ready = ("structure_ready", "module_ready", "simulate_ready",
                      "kinetic_overlay_declared_synthetic", "buffer_closure_declared",
                      "boundary_closure_declared", "conservation_structural_exact",
                      "conservation_numerical_passed", "trajectory_nonnegative")
    report.check(
        "claim", "H5-CLAIM-001",
        all(readiness.get(name) is True for name in required_ready),
        repr({name: readiness.get(name) for name in required_ready}),
        path="/report/readiness",
    )
    closed = {
        "fit_ready": False,
        "identify_ready": False,
        "real_kinetics_claimed": False,
        "experimental_data_used": False,
    }
    report.check(
        "claim", "H5-CLAIM-002",
        all(readiness.get(name) is value for name, value in closed.items()),
        repr({name: readiness.get(name) for name in closed}),
        path="/report/readiness",
    )
    report.check(
        "claim", "H5-CLAIM-003",
        readiness.get("kinetic_overlay_required") is True
        and readiness.get("g4_decision") == STAGE_H_G4_DECISION == "NO_GO",
        repr({key: readiness.get(key) for key in ("kinetic_overlay_required", "g4_decision")}),
        path="/report/readiness",
    )
    report.check(
        "claim", "H5-CLAIM-004", payload.g4_decision == "NO_GO", payload.g4_decision,
        path="/report/g4_decision",
    )
    report.check(
        "claim", "H5-CLAIM-005",
        payload.nonnegative is True and float(payload.min_state) >= 0.0,
        f"min_state={payload.min_state}", path="/report/min_state",
    )
    claims = " ".join(payload.claims).lower()
    violated = [phrase for phrase in FORBIDDEN_CLAIM_PHRASES if phrase in claims]
    report.check(
        "claim", "H5-CLAIM-006", not violated, repr(violated), path="/report/claims",
    )
    disabled = " ".join(payload.disabled_claims).lower()
    for phrase in ("measured kinetics", "fitted or identified parameters",
                   "real flux", "g4 integration"):
        report.check(
            "claim", f"H5-CLAIM-007-{phrase.replace(' ', '-')}",
            phrase in disabled, f"disabled claim {phrase!r} is missing",
            path="/report/disabled_claims",
        )
    scope = str(payload.simulation_ready_scope).lower()
    report.check(
        "claim", "H5-CLAIM-008",
        "declared synthetic overlay" in scope and "no measured kinetics" in scope,
        str(payload.simulation_ready_scope), path="/report/simulation_ready_scope",
    )
    report.check(
        "claim", "H5-CLAIM-009",
        tuple(payload.claims) == STAGE_H_DECLARED_CLAIMS
        and tuple(payload.disabled_claims) == STAGE_H_DISABLED_CLAIMS,
        "declared/disabled claim lists drift from the reviewed H-3b constants",
        path="/report/claims",
    )

    # Independent re-evaluation of the executed physics invariants, so the
    # verifier does not merely repeat the report's own numbers.
    states = np.asarray(demo.result.states, dtype=float)
    conservation_ok = True
    for index, state_id in enumerate(payload.state_order):
        start = float(states[0, index])
        expected_start = float(STAGE_H_DEFAULT_INITIAL[state_id])
        if start != expected_start:
            conservation_ok = False
    report.check(
        "claim", "H5-CLAIM-010", conservation_ok,
        f"initial state {states[0].tolist()} != {dict(STAGE_H_DEFAULT_INITIAL)}",
        path="/result/states/0",
    )
    final_state = dict(payload.final_state)
    report.check(
        "claim", "H5-CLAIM-011",
        final_state["Glc"] < STAGE_H_DEFAULT_INITIAL["Glc"]
        and final_state["Glc"] > 0.0
        and final_state["F6P"] > STAGE_H_DEFAULT_INITIAL["F6P"]
        and final_state["G6P"] > 0.0 and final_state["F16BP"] >= 0.0,
        repr(final_state), path="/report/final_state",
    )
    final_fluxes = dict(payload.final_fluxes)
    report.check(
        "claim", "H5-CLAIM-012",
        set(final_fluxes) == set(payload.channel_order)
        and all(value >= 0.0 for value in final_fluxes.values())
        and abs(final_fluxes[STAGE_H_BOUNDARY_SOURCE_ID]
                - float(payload.parameter_bindings["j_glucose_in"])) <= 1e-15
        and abs(final_fluxes[STAGE_H_BOUNDARY_SINK_ID]
                - float(payload.parameter_bindings["k_sink"]) * final_state["F16BP"]) <= 1e-15,
        repr(final_fluxes), path="/report/final_fluxes",
    )


def check_no_real_data_path(report: Report) -> None:
    """Statically prove the H-3b demo path imports no network/fit/real-data code."""

    for source in MODULE_SOURCES:
        report.check(
            "claim", f"H5-CLAIM-020-{source.name}", source.is_file(),
            f"missing module source {source}", path=str(source),
        )
        if not source.is_file():
            continue
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        network: list[str] = []
        real_data: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in FORBIDDEN_IMPORT_ROOTS:
                        network.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    module = node.module or ""
                    if module.split(".")[0] in FORBIDDEN_CYTOWEAVE_IMPORTS:
                        real_data.append(module)
                    continue
                module = node.module or ""
                root = module.split(".")[0]
                if root in FORBIDDEN_IMPORT_ROOTS:
                    network.append(module)
                elif root == "cytoweave" and len(module.split(".")) > 1:
                    if module.split(".")[1] in FORBIDDEN_CYTOWEAVE_IMPORTS:
                        real_data.append(module)
        report.check(
            "claim", f"H5-CLAIM-021-{source.name}", not network,
            repr(network), path=str(source.relative_to(ROOT)),
        )
        report.check(
            "claim", f"H5-CLAIM-022-{source.name}", not real_data,
            repr(real_data), path=str(source.relative_to(ROOT)),
        )


# ---------------------------------------------------------------------------
# Overlay binding


def _missing_overlay_is_rejected(root: Path, fixture: Path, report: Report) -> None:
    target = root / "fixture-without-overlay"
    shutil.copytree(fixture, target)
    (target / "kinetic_overlay.json").unlink()
    try:
        demo = run_stage_h_demo(fixture_dir=target)
    except ContractError as error:
        codes = _contract_codes(error)
        report.check(
            "overlay", "H5-OVERLAY-001", "E-OVERLAY-001" in codes, repr(codes),
            path="rejected/missing-overlay",
        )
        report.check(
            "overlay", "H5-OVERLAY-002",
            all(diagnostic.code == "E-OVERLAY-001" for diagnostic in error.report.errors),
            repr(codes), path="rejected/missing-overlay",
        )
    except Exception as error:  # pragma: no cover - must stay a registered rejection
        report.check(
            "overlay", "H5-OVERLAY-001", False,
            f"{type(error).__name__}: {error}", path="rejected/missing-overlay",
        )
    else:  # pragma: no cover - a missing overlay must never simulate
        report.check(
            "overlay", "H5-OVERLAY-001", False,
            f"a fixture without kinetic_overlay.json executed (digest {demo.report.overlay_digest})",
            path="rejected/missing-overlay",
        )


def _tampered_overlay_is_rejected(root: Path, report: Report) -> None:
    payload = json.loads((root / "input-overlay.json").read_text(encoding="utf-8"))
    mutated = False
    for parameter in payload.get("parameters", []):
        if parameter.get("id") == "k_HK":
            parameter["value"] = float(parameter["value"]) * 1.04
            mutated = True
    report.check(
        "overlay", "H5-OVERLAY-003", mutated, "could not locate k_HK to build a tampered overlay",
        path="rejected/tampered-overlay",
    )
    if not mutated:
        return
    tampered = root / "kinetic_overlay_tampered.json"
    tampered.write_text(json.dumps(payload, sort_keys=True, indent=2), encoding="utf-8")
    try:
        demo = run_stage_h_demo(overlay_path=tampered)
    except ContractError as error:
        codes = _contract_codes(error)
        report.check(
            "overlay", "H5-OVERLAY-004", "E-OVERLAY-001" in codes, repr(codes),
            path="rejected/tampered-overlay",
        )
    except Exception as error:  # pragma: no cover - must stay a registered rejection
        report.check(
            "overlay", "H5-OVERLAY-004", False,
            f"{type(error).__name__}: {error}", path="rejected/tampered-overlay",
        )
    else:  # pragma: no cover - a modified overlay must never be bound
        report.check(
            "overlay", "H5-OVERLAY-004", False,
            f"a modified overlay executed with digest {demo.report.overlay_digest}",
            path="rejected/tampered-overlay",
        )
    # The declared reviewed overlay is untouched by the rejected attempt.
    declared = load_overlay(root / "input-overlay.json")
    report.check(
        "overlay", "H5-OVERLAY-005", declared.digest == PINNED_OVERLAY_DIGEST,
        declared.digest, path="fixture/kinetic_overlay.json",
    )


def check_overlay_binding(report: Report, demo: Any, fixture: Path, root: Path) -> None:
    overlay = demo.overlay
    payload = demo.report
    report.check(
        "overlay", "H5-OVERLAY-010",
        overlay.digest == payload.overlay_digest == demo.structure.overlay_digest
        == PINNED_OVERLAY_DIGEST,
        f"{overlay.digest} / {payload.overlay_digest}", path="/report/overlay_digest",
    )
    report.check(
        "overlay", "H5-OVERLAY-011",
        overlay.overlay_id == payload.overlay_id
        and overlay.version == payload.overlay_version
        and overlay.overlay_id == "stage_h_human_glycolysis_kinetic_overlay_v1",
        f"{payload.overlay_id}@{payload.overlay_version}",
        path="/report/overlay_id",
    )
    provenance = dict(overlay.provenance)
    report.check(
        "overlay", "H5-OVERLAY-012",
        provenance.get("declared_synthetic") is True
        and "not measured" in str(provenance.get("declared_synthetic_statement", "")).lower(),
        repr(provenance.get("declared_synthetic_statement")),
        path="/overlay/provenance/declared_synthetic",
    )
    report.check(
        "overlay", "H5-OVERLAY-013",
        all(parameter.evidence_class == "declared_synthetic" for parameter in overlay.parameters)
        and all(parameter.review_status == "declared_synthetic_pending_maintainer_review"
                for parameter in overlay.parameters),
        "a declared-synthetic parameter carries a non-synthetic evidence class",
        path="/overlay/parameters",
    )
    report.check(
        "overlay", "H5-OVERLAY-014",
        tuple(reaction.reaction_id for reaction in overlay.reactions)
        == tuple(reaction.reaction_id for reaction in STAGE_H_EXECUTABLE_REACTIONS),
        repr(tuple(reaction.reaction_id for reaction in overlay.reactions)),
        path="/overlay/reactions",
    )
    report.check(
        "overlay", "H5-OVERLAY-015",
        dict(provenance.get("source_digests", {})) == PINNED_FIXTURE_SHA256,
        repr(provenance.get("source_digests")), path="/overlay/provenance/source_digests",
    )
    report.check(
        "overlay", "H5-OVERLAY-016",
        str(overlay.source_release) == STAGE_H_RELEASE,
        repr(overlay.source_release), path="/overlay/source_release",
    )
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fixture / "kinetic_overlay.json", root / "input-overlay.json")
    _missing_overlay_is_rejected(root, fixture, report)
    _tampered_overlay_is_rejected(root, report)

    # Readiness is enabled only together with the declared overlay: the default
    # run (declared overlay) is ready; both rejected runs above produced no
    # readiness report at all.
    report.check(
        "overlay", "H5-OVERLAY-017",
        dict(payload.readiness)["simulate_ready"] is True
        and dict(payload.readiness)["structure_ready"] is True
        and dict(payload.readiness)["module_ready"] is True,
        "declared-overlay readiness is not true",
        path="/report/readiness",
    )


# ---------------------------------------------------------------------------
# Conservation certificate


def check_conservation(report: Report, demo: Any) -> None:
    certificate = demo.report.conservation
    model = demo.model
    matrix = np.asarray(certificate.matrix, dtype=np.int64)
    report.check(
        "conservation", "H5-CONSERV-001",
        tuple(tuple(int(value) for value in row) for row in matrix) == PINNED_INTERNAL_MATRIX,
        repr(matrix.tolist()), path="/conservation/matrix",
    )
    report.check(
        "conservation", "H5-CONSERV-002",
        tuple(certificate.vector) == PINNED_CONSERVATION_VECTOR
        == STAGE_H_CONSERVATION_VECTOR,
        repr(certificate.vector), path="/conservation/vector",
    )
    report.check(
        "conservation", "H5-CONSERV-003",
        certificate.exact is True and tuple(certificate.product) == (0, 0, 0),
        f"exact={certificate.exact} product={certificate.product}",
        path="/conservation/product",
    )
    # Independent re-derivation from the compiled model, not from the report.
    independent = state_change_matrix(model)
    internal_columns = [
        model.channel_order.index(channel_id) for channel_id in STAGE_H_INTERNAL_CHANNEL_IDS
    ]
    independent_internal = np.asarray(independent[:, internal_columns], dtype=np.int64)
    product = np.asarray(PINNED_CONSERVATION_VECTOR, dtype=np.int64) @ independent_internal
    report.check(
        "conservation", "H5-CONSERV-004",
        np.array_equal(product, np.zeros(3, dtype=np.int64))
        and np.array_equal(independent_internal, matrix),
        f"L^T N = {product.tolist()}", path="/conservation/matrix",
    )
    rank = int(np.linalg.matrix_rank(independent_internal.astype(float)))
    nullity = independent_internal.shape[0] - rank
    report.check(
        "conservation", "H5-CONSERV-005",
        rank == 3 and nullity == 1,
        f"rank={rank} nullity={nullity}", path="/conservation/matrix",
    )
    report.check(
        "conservation", "H5-CONSERV-006",
        certificate.numerical_residual_tolerance == PINNED_CONSERVATION_TOLERANCE
        == STAGE_H_CONSERVATION_RESIDUAL_TOLERANCE,
        str(certificate.numerical_residual_tolerance),
        path="/conservation/numerical_residual_tolerance",
    )
    report.check(
        "conservation", "H5-CONSERV-007",
        certificate.rhs_residual_tolerance == PINNED_RHS_TOLERANCE
        == STAGE_H_RHS_RESIDUAL_TOLERANCE,
        str(certificate.rhs_residual_tolerance),
        path="/conservation/rhs_residual_tolerance",
    )
    report.check(
        "conservation", "H5-CONSERV-008",
        certificate.numerical_residual_passed is True
        and certificate.numerical_residual_max <= certificate.numerical_residual_tolerance,
        f"{certificate.numerical_residual_max:.3e} / {certificate.numerical_residual_tolerance:.1e}",
        path="/conservation/numerical_residual_max",
    )
    report.check(
        "conservation", "H5-CONSERV-009",
        certificate.rhs_residual_passed is True
        and certificate.rhs_residual_max <= certificate.rhs_residual_tolerance,
        f"{certificate.rhs_residual_max:.3e} / {certificate.rhs_residual_tolerance:.1e}",
        path="/conservation/rhs_residual_max",
    )
    report.check(
        "conservation", "H5-CONSERV-010",
        certificate.numerical_residual_times == certificate.rhs_residual_times - 2
        == demo.report.trajectory_points - 2
        and certificate.rhs_residual_times == demo.report.trajectory_points,
        f"central={certificate.numerical_residual_times} "
        f"rhs={certificate.rhs_residual_times} points={demo.report.trajectory_points}",
        path="/conservation/numerical_residual_times",
    )
    report.check(
        "conservation", "H5-CONSERV-011",
        tuple(certificate.internal_channel_order) == STAGE_H_INTERNAL_CHANNEL_IDS
        and tuple(certificate.boundary_channel_order)
        == (STAGE_H_BOUNDARY_SOURCE_ID, STAGE_H_BOUNDARY_SINK_ID)
        and tuple(certificate.buffer_parameter_ids) == BUFFER_PARAMETER_IDS
        and certificate.boundary_excluded is True,
        "certificate boundary/buffer ownership drift",
        path="/conservation/boundary_channel_order",
    )

    # Independent re-computation of the declared numerical balance from the
    # executed trajectory (central difference against the boundary balance).
    times = np.asarray(demo.result.time, dtype=float)
    states = np.asarray(demo.result.states, dtype=float)
    j_glucose_in = float(demo.report.parameter_bindings["j_glucose_in"])
    k_sink = float(demo.report.parameter_bindings["k_sink"])
    f16bp_index = demo.report.state_order.index("F16BP")
    hexose = states.sum(axis=1)
    residuals = [
        abs(float((hexose[index + 1] - hexose[index - 1])
                  / (times[index + 1] - times[index - 1])
                  - (j_glucose_in - k_sink * float(states[index, f16bp_index]))))
        for index in range(1, len(times) - 1)
    ]
    recomputed = max(residuals) if residuals else 0.0
    report.check(
        "conservation", "H5-CONSERV-012",
        abs(recomputed - certificate.numerical_residual_max) <= 1e-15,
        f"independent central-difference residual {recomputed:.6e} "
        f"!= certificate {certificate.numerical_residual_max:.6e}",
        path="/conservation/numerical_residual_max",
    )


# ---------------------------------------------------------------------------
# Deterministic replay


def check_replay(report: Report, first: Any, second: Any) -> None:
    digests = (
        "simulation_digest", "model_digest", "problem_digest", "compiled_digest",
        "structure_digest", "overlay_digest", "manifest_digest",
        "reactome_snapshot_digest", "entity_map_digest", "rhea_snapshot_digest",
        "regulation_evidence_digest",
    )
    for name in digests:
        report.check(
            "replay", f"H5-REPLAY-001-{name}",
            getattr(first.report, name) == getattr(second.report, name),
            f"{getattr(first.report, name)} != {getattr(second.report, name)}",
            path=f"/report/{name}",
        )
    report.check(
        "replay", "H5-REPLAY-002",
        np.array_equal(np.asarray(first.result.states), np.asarray(second.result.states))
        and np.array_equal(np.asarray(first.result.time), np.asarray(second.result.time)),
        "state/time arrays differ across two deterministic runs",
        path="/result/states",
    )
    report.check(
        "replay", "H5-REPLAY-003",
        dict(first.report.final_state) == dict(second.report.final_state)
        and dict(first.report.final_fluxes) == dict(second.report.final_fluxes),
        "final state or flux report differs across two deterministic runs",
        path="/report/final_state",
    )
    report.check(
        "replay", "H5-REPLAY-004",
        dict(first.report.readiness) == dict(second.report.readiness),
        "readiness differs across two deterministic runs",
        path="/report/readiness",
    )


# ---------------------------------------------------------------------------
# Report assembly


def _payload(report: Report, fixture: Path, digests: dict[str, str], demo: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "verifier": "tools/verify/verify_stage_h_demo.py",
        "design_schema_version": "stage-h-demo-verification-v1",
        "fixture": str(fixture),
        "offline": True,
        "network_used": False,
        "real_data_used": False,
        "fit_or_identify_used": False,
        "source_release": {"Reactome": STAGE_H_RELEASE, "Rhea": STAGE_H_RHEA_RELEASE},
        "licenses": {
            "Reactome": "CC0 1.0",
            "Rhea": "CC BY 4.0",
            "UniProt": "CC BY 4.0",
            "ChEBI": "CC BY 4.0",
            "regulation_evidence": "citation metadata only",
            "kinetic_overlay": "project-declared synthetic demonstration values",
        },
        "species": {"organism": "Homo sapiens", "ncbi_taxon_id": 9606},
        "compartments": ["cytosol"],
        "compartment": "cytosol",
        "assembly_digest": None,
        "assembly_note": (
            "the H-3b demo binds one validated ProblemSpec directly; "
            "no AssemblyResult is executed by this demo"
        ),
        "pinned_digests": {
            **{name: value for name, value in digests.items()},
            "overlay_digest": PINNED_OVERLAY_DIGEST,
        },
        "checks_run": report.checks,
        "failures": report.failures,
        "ok": report.ok,
        "exit_code": report.exit_code(),
    }
    if demo is not None:
        demo_report = demo.report
        certificate = demo_report.conservation
        payload.update({
            "slice_id": demo_report.slice_id,
            "selected_stable_ids": list(STAGE_H_INTERNAL_CHANNEL_IDS),
            "mapping_digest": demo_report.entity_map_digest,
            "regulation_edge_ids": list(demo_report.structure_evidence["regulation_edge_ids"]),
            "excluded_records": (
                [
                    {
                        "record_type": "evidence_only_reaction",
                        "record_id": record["reaction_id"],
                        "source_version": record["stIdVersion"],
                        "reason": record["reason"],
                    }
                    for record in demo_report.structure_evidence["evidence_only_records"]
                ]
                + [
                    {
                        "record_type": "excluded_participant",
                        "record_id": record["stId"],
                        "chebi_id": record["chebi_id"],
                        "role": record["role"],
                        "reason": record["reason"],
                    }
                    for record in demo_report.structure_evidence["excluded_participants"]
                ]
                + [
                    {
                        "record_type": "evidence_only_regulation",
                        "record_id": edge["edge_id"],
                        "reaction_id": edge["reaction_id"],
                        "reason": "citation-only regulation evidence; no executable rate law",
                    }
                    for edge in demo.structure.regulation_edges
                ]
            ),
            "overlay": {
                "overlay_id": demo_report.overlay_id,
                "overlay_version": demo_report.overlay_version,
                "overlay_digest": demo_report.overlay_digest,
                "declared_synthetic": True,
                "unit_projection": _as_jsonable(demo_report.unit_projection),
            },
            "state_order": list(demo_report.state_order),
            "state_units": list(demo_report.state_units),
            "channel_order": list(demo_report.channel_order),
            "internal_channel_order": list(demo_report.internal_channel_order),
            "boundary_channel_order": list(demo_report.boundary_channel_order),
            "buffer_closures": [
                {
                    "parameter_id": closure.parameter_id,
                    "level": closure.level,
                    "unit": closure.unit,
                    "role": closure.role,
                    "fixed": closure.fixed,
                    "dynamic_state": closure.dynamic_state,
                    "reaction_roles": list(closure.reaction_roles),
                }
                for closure in demo_report.buffer_closures
            ],
            "boundary_ports": [
                {
                    "channel_id": item.channel_id,
                    "kind": item.kind,
                    "state": item.state,
                    "parameter_id": item.parameter_id,
                    "value": item.value,
                    "unit": item.unit,
                    "rate_law": item.rate_law,
                    "observed_data": item.observed_data,
                    "excluded_from_conserved_claim": item.excluded_from_conserved_claim,
                }
                for item in demo_report.boundary_declarations
            ],
            "conservation": {
                "constraint_id": certificate.constraint_id,
                "vector": list(certificate.vector),
                "matrix": [list(row) for row in certificate.matrix],
                "product": list(certificate.product),
                "exact": certificate.exact,
                "matrix_rank": int(np.linalg.matrix_rank(
                    np.asarray(certificate.matrix, dtype=float),
                )),
                "left_nullity": 4 - int(np.linalg.matrix_rank(
                    np.asarray(certificate.matrix, dtype=float),
                )),
                "numerical_residual_max": certificate.numerical_residual_max,
                "numerical_residual_tolerance": certificate.numerical_residual_tolerance,
                "numerical_residual_passed": certificate.numerical_residual_passed,
                "rhs_residual_max": certificate.rhs_residual_max,
                "rhs_residual_tolerance": certificate.rhs_residual_tolerance,
                "rhs_residual_passed": certificate.rhs_residual_passed,
                "boundary_excluded": certificate.boundary_excluded,
            },
            "digests": {
                "manifest_digest": demo_report.manifest_digest,
                "structure_digest": demo_report.structure_digest,
                "reactome_snapshot_digest": demo_report.reactome_snapshot_digest,
                "rhea_snapshot_digest": demo_report.rhea_snapshot_digest,
                "entity_map_digest": demo_report.entity_map_digest,
                "regulation_evidence_digest": demo_report.regulation_evidence_digest,
                "model_digest": demo_report.model_digest,
                "problem_digest": demo_report.problem_digest,
                "compiled_digest": demo_report.compiled_digest,
                "simulation_digest": demo_report.simulation_digest,
            },
            "backend": demo_report.backend,
            "solver": dict(demo_report.solver),
            "parameter_bindings": dict(demo_report.parameter_bindings),
            "final_state": dict(demo_report.final_state),
            "final_fluxes": dict(demo_report.final_fluxes),
            "min_state": demo_report.min_state,
            "trajectory_points": demo_report.trajectory_points,
            "readiness": dict(demo_report.readiness),
            "g4_decision": demo_report.g4_decision,
            "g4_blockers": [
                "no measured or calibrated kinetics for the human slice",
                "no real-data binding or identification is opened",
                "G4 real-data decision gate remains closed",
            ],
            "claims": list(demo_report.claims),
            "disabled_claims": list(demo_report.disabled_claims),
            "simulation_ready_scope": demo_report.simulation_ready_scope,
        })
    return _as_jsonable(payload)


def _markdown(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Stage H-3b 可执行通路演示 — 离线验证报告\n")
    lines.append(f"- 验证器：`{payload['verifier']}`")
    lines.append(f"- 结果：**{'PASS' if payload['ok'] else 'FAIL'}**（退出码 {payload['exit_code']}）")
    lines.append(f"- 检查数：{payload['checks_run']}，失败数：{len(payload['failures'])}")
    lines.append("- 网络：关闭；真实数据绑定：无；拟合/识别：无\n")
    lines.append("## 固定夹具与来源\n")
    lines.append("| 项目 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| 夹具 | `{payload['fixture']}` |")
    lines.append("| 物种 | Homo sapiens（NCBI taxon 9606） |")
    lines.append(f"| 区室 | {payload['compartment']} |")
    lines.append("| 来源 release | Reactome 98；Rhea 2026_04 |")
    lines.append("| 许可 | " + "；".join(f"{key} {value}" for key, value in payload["licenses"].items()) + " |")
    for name, digest in payload["pinned_digests"].items():
        lines.append(f"| `{name}` | `{digest}` |")
    if "digests" in payload:
        lines.append("\n## 运行摘要\n")
        lines.append("| 项目 | 值 |")
        lines.append("|---|---|")
        lines.append(f"| slice | `{payload['slice_id']}` |")
        lines.append(f"| 状态顺序 | {', '.join(payload['state_order'])}（{', '.join(payload['state_units'])}） |")
        lines.append(f"| 内部通道 | {', '.join(payload['internal_channel_order'])} |")
        lines.append(f"| 边界端口 | {', '.join(payload['boundary_channel_order'])} |")
        lines.append(f"| overlay | `{payload['overlay']['overlay_id']}@{payload['overlay']['overlay_version']}` |")
        lines.append(f"| overlay digest | `{payload['overlay']['overlay_digest']}` |")
        lines.append(f"| 后端 / 求解器 | {payload['backend']} / {payload['solver']['method']} |")
        lines.append(f"| 轨迹采样点 | {payload['trajectory_points']} |")
        lines.append(f"| model / problem / simulation digest | `{payload['digests']['model_digest']}` / `{payload['digests']['problem_digest']}` / `{payload['digests']['simulation_digest']}` |")
        lines.append("\n## 守恒证书\n")
        conservation = payload["conservation"]
        lines.append(f"- 内部反应矩阵：`{conservation['matrix']}`")
        lines.append(f"- 左零向量 `L = {tuple(conservation['vector'])}`，`LᵀN = {tuple(conservation['product'])}`，精确：`{conservation['exact']}`")
        lines.append(f"- 矩阵秩 / 左零维度：{conservation['matrix_rank']} / {conservation['left_nullity']}")
        lines.append(f"- 数值六碳糖残差：`{conservation['numerical_residual_max']:.3e}` ≤ 容差 `{conservation['numerical_residual_tolerance']:.1e}`（通过：`{conservation['numerical_residual_passed']}`）")
        lines.append(f"- ODE 右端残差：`{conservation['rhs_residual_max']:.3e}` ≤ 容差 `{conservation['rhs_residual_tolerance']:.1e}`（通过：`{conservation['rhs_residual_passed']}`）")
        lines.append(f"- 边界通道/固定 buffer 排除在守恒主张之外：`{conservation['boundary_excluded']}`\n")
        lines.append("数值残差只是执行校验；精确证书是结构性质，两者不能互相替代。\n")
        lines.append("## Readiness 与 G4\n")
        lines.append("| 字段 | 值 |")
        lines.append("|---|---|")
        for name, value in payload["readiness"].items():
            lines.append(f"| `{name}` | `{value}` |")
        lines.append(f"\nG4 决策：`{payload['g4_decision']}`（保持关闭）\n")
        lines.append("**允许声明**：")
        for claim in payload["claims"]:
            lines.append(f"- {claim}")
        lines.append("\n**禁用声明**：")
        for claim in payload["disabled_claims"]:
            lines.append(f"- {claim}")
        lines.append("\n## 排除与 evidence-only 记录\n")
        lines.append("| 类型 | 记录 | 说明 |")
        lines.append("|---|---|---|")
        for record in payload.get("excluded_records", ()):
            record_id = record.get("record_id", "")
            reason = str(record.get("reason", "")).replace("|", "\\|")
            lines.append(f"| {record.get('record_type', '')} | `{record_id}` | {reason} |")
        lines.append("\n## 缓冲与边界\n")
        lines.append("| buffer | 浓度 | 单位 | 角色 | 固定参数 | 动态状态 |")
        lines.append("|---|---|---|---|---|---|")
        for closure in payload["buffer_closures"]:
            lines.append(
                f"| `{closure['parameter_id']}` | {closure['level']} | {closure['unit']} | {closure['role']} "
                f"| `{closure['fixed']}` | `{closure['dynamic_state']}` |"
            )
        lines.append("\n| 边界 | 种类 | 状态 | 参数 | 速率律 | 观测数据 |")
        lines.append("|---|---|---|---|---|---|")
        for port in payload["boundary_ports"]:
            lines.append(
                f"| `{port['channel_id']}` | {port['kind']} | {port['state']} | `{port['parameter_id']}` "
                f"| `{port['rate_law']}` | `{port['observed_data']}` |"
            )
        lines.append("\n单位投影（显式、非静默）：")
        for channel_id, entry in payload["overlay"]["unit_projection"].items():
            lines.append(
                f"- `{channel_id}`：overlay 输出 `{entry['overlay_output_unit']}` → "
                f"可执行倾向 `{entry['executable_propensity_unit']}`，"
                f"参考浓度 `{entry['reference_concentration']}`，数值缩放 {entry['numeric_scale']}"
            )
    if payload["failures"]:
        lines.append("\n## 失败项\n")
        for failure in payload["failures"]:
            lines.append(
                f"- [{failure['category']}] `{failure['code']}` {failure['path']}: {failure['detail']}"
            )
    else:
        lines.append("\n## 结论\n")
        lines.append(
            "固定夹具字节、声明 synthetic overlay、精确内部守恒证书、数值六碳糖平衡、"
            "确定性重放与 readiness/G4 边界全部通过。该演示只证明声明模型路径可执行且守恒证书成立，"
            "不证明真实通量、真实动力学或参数识别。"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline deterministic verification of the Stage H-3b executable pathway demo.",
    )
    parser.add_argument(
        "--fixture-dir", type=Path, default=None,
        help="Stage H-2 fixture directory (default: the repository fixture).",
    )
    parser.add_argument("--json", type=Path, default=None, help="Write the JSON report here.")
    parser.add_argument("--markdown", type=Path, default=None, help="Write the Markdown report here.")
    args = parser.parse_args(argv)

    fixture = (args.fixture_dir if args.fixture_dir is not None
               else default_stage_h_fixture_dir()).resolve()
    report = Report()
    report.check(
        "schema", "H5-SCHEMA-000", fixture.is_dir(),
        f"fixture directory missing: {fixture}", path=str(fixture),
    )
    digests = check_source_pins(report, fixture)

    demo = None
    if fixture.is_dir() and not report.failures:
        try:
            demo = run_stage_h_demo(fixture_dir=fixture)
        except ContractError as error:
            report.check(
                "schema", "H5-SCHEMA-000", False,
                f"run_stage_h_demo rejected the declared fixture: {_contract_codes(error)}",
                path="/run",
            )
        except Exception as error:  # pragma: no cover - unexpected runtime failure
            report.check(
                "schema", "H5-SCHEMA-000", False, f"{type(error).__name__}: {error}", path="/run",
            )
    if demo is not None:
        check_report_schema(report, demo)
        check_structure_evidence(report, demo)
        check_readiness(report, demo)
        check_no_real_data_path(report)
        check_conservation(report, demo)
        try:
            second = run_stage_h_demo(fixture_dir=fixture)
        except ContractError as error:  # pragma: no cover - deterministic path
            report.check(
                "replay", "H5-REPLAY-000", False,
                f"the repeat run failed: {_contract_codes(error)}", path="/run/replay",
            )
        else:
            check_replay(report, demo, second)
        with tempfile.TemporaryDirectory(prefix="stage-h-demo-verify-") as temporary:
            check_overlay_binding(report, demo, fixture, Path(temporary) / "rejected")

    payload = _payload(report, fixture, digests, demo)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_markdown(payload), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    if report.ok:
        print(f"Stage H demo: {report.checks} checks PASS (offline, deterministic)")
    else:
        print(
            f"Stage H demo: {len(report.failures)} FAILURE(S) across {report.checks} checks "
            f"| exit category: {_failure_category(report)}"
        )
        for failure in report.failures:
            print(
                f"  [{failure['category']}] {failure['code']} {failure['path']}: "
                f"{failure['detail']}"
            )
    return report.exit_code()


def _failure_category(report: Report) -> str:
    for category in EXIT_ORDER:
        if any(failure["category"] == category for failure in report.failures):
            return category
    return "none"


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
