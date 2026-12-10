#!/usr/bin/env python3
"""Offline, deterministic verifier for the Stage J-5 simulation-only design.

The Stage J design (``docs/design/stage-j-real-data-recovery.md`` §5 and the
J-5 row of §6) ranks next experiments by expected information gain but never
executes anything.  This tool re-runs the declared synthetic design pipeline
from the committed Stage J declarations with no network, no real-data fit, no
device and no experiment, and checks in the declared order:

* **schema** -- the frozen report has the declared schema/version, the complete
  §5 flag set with the simulation-only values, a consistent score/count ledger
  and a JSON-safe payload with no local absolute path or real-data marker;
* **source drift** -- the Stage J model declarations still match the design
  space (arms, grids, panels, candidates), the public design API is complete,
  and neither the design module nor the verifier imports a network or process
  client;
* **ranking** -- the best design is a declared full-panel stimulated design,
  the discriminating designs outrank the declared zero-gain schedules, the
  independent-seed ranking is stable (top-k set and rank correlation), and a
  deterministic replay reproduces the report digest exactly;
* **negative controls** -- the vehicle-only and baseline-only schedules return
  exactly zero gain (``NOT_DISCRIMINATING``), a collapsed prior makes the four
  candidates identical with exactly zero gain, and a near-equivalent mechanism
  pair stays below the declared zero-gain threshold;
* **cost/budget** -- every declared cost breakdown matches its design, the
  over-budget designs are reported ``NOT_TESTABLE`` (never dropped), the
  budget-boundary design is feasible, and the EIG-vs-cost Pareto frontier is
  non-dominated, cost-ordered and drawn from the evaluated set;
* **provenance** -- the report and assumptions keep every real-execution,
  network, device and claim flag closed, and the JSON payload contains no
  real-data accession or local absolute path;
* **replay** -- two independent runs produce identical report digests and
  identical serialized evidence.

Exit codes (default Stage J-5 offline smoke):

    0  pass
    1  schema / report-shape failure
    2  source drift (declared model/design space or a network/process import)
    3  ranking failure (best design, ordering or stability)
    4  negative-control failure (nonzero gain where zero gain is required)
    5  cost / budget / Pareto failure
    6  provenance / flag failure (a closed claim opened)
    7  replay / determinism failure

The JSON report is written with ``--json`` and a human-readable Markdown report
with ``--markdown``.  Every number is synthetic Stage J design output; none of
it is a mechanism claim, an admission result or permission to run an experiment.

Run from the repository root:

    PYTHONPATH=src python3 tools/verify/verify_stage_j_design.py --synthetic-smoke
    PYTHONPATH=src python3 tools/verify/verify_stage_j_design.py --synthetic-smoke \\
        --json /tmp/stage-j-design.json --markdown /tmp/stage-j-design.md
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from cytoweave.errors import ContractError
import cytoweave.stage_j_design as design
import cytoweave.stage_j_model as model


ROOT = Path(__file__).resolve().parents[2]
DESIGN_MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_j_design.py"
VERIFIER_PATH = Path(__file__).resolve()
REPORT_SCHEMA = "cytoweave.stage_j.design_verifier/v1"
SURROGATE_ID = design.SURROGATE_ID

#: Declared full-panel stimulated designs that may legitimately be ranked best.
#: The minutes and seconds windows are declared as separate experiments, so the
#: "best" label is allowed to alternate between them under Monte Carlo noise.
STABLE_BEST_IDS = frozenset({
    "u_min_rABC_rep1",
    "u_min_rABC_rep2",
    "u_sec_rABC_rep1",
    "u_min_egf2_rABC",
})
#: Designs that must be reported as declared zero-gain negative controls.
REQUIRED_NEGATIVE_CONTROL_IDS = frozenset({"u_vehicle_only", "u_baseline_only"})
#: Designs that must be reported over budget under the default budget.
REQUIRED_INFEASIBLE_IDS = frozenset({"u_sec_rABC_rep2", "u_min_rABC_rep3"})
#: Designs that must be rejected before scoring (§5 authorization rule).
REQUIRED_REJECTED_IDS = frozenset({
    "u_unregistered_arm", "u_missing_control",
    "u_unregistered_panel", "u_unregistered_grid",
})
#: Zero-gain tolerance (nats) of the declared negative controls.
ZERO_GAIN_TOLERANCE = design.DEFAULT_ZERO_GAIN_NATS
#: Closed provenance flag values enforced by the report contract.
CLOSED_FLAGS = {
    "real_experiment_executed": False,
    "real_measured_data_used": False,
    "real_data_admission_evaluated": False,
    "network_used": False,
    "device_connected": False,
    "execution_interface_available": False,
    "procurement_interface_available": False,
    "mechanism_claim": False,
}
#: Import roots that would violate the offline-only boundary.
FORBIDDEN_IMPORTS = frozenset({
    "socket", "ssl", "urllib", "http", "requests", "httpx", "aiohttp",
    "ftplib", "smtplib", "telnetlib", "xmlrpc", "asyncio", "subprocess",
})
#: Real-data accession markers that must never appear in the design report.
REAL_DATA_MARKERS = (
    "PXD003660", "PXD044049", "GSE50107", "ST003260", "MSV000080800",
)
#: Local absolute-path markers that must never appear in the report payload.
LOCAL_PATH_MARKERS = ("/Users/", "/home/", "/private/", "file://", "C:\\", "D:\\")


class CheckFailure(Exception):
    """One declared verifier check group failed with its exit code."""

    def __init__(self, code: int, group: str, message: str) -> None:
        super().__init__(message)
        self.code = int(code)
        self.group = group
        self.message = message


def _require(condition: bool, code: int, group: str, message: str) -> None:
    if not condition:
        raise CheckFailure(code, group, message)


def _check_schema(report: design.JDesignReport, payload: dict[str, Any]) -> dict[str, Any]:
    _require(
        report.schema_version == design.DESIGN_SCHEMA, 1, "schema",
        f"report schema {report.schema_version!r} is not {design.DESIGN_SCHEMA!r}",
    )
    _require(
        payload.get("schema_version") == design.DESIGN_SCHEMA, 1, "schema",
        "serialized report lost its schema version",
    )
    _require(
        set(report.flags) == set(design.REPORT_FLAG_KEYS), 1, "schema",
        "the report flag set is not the declared §5 flag set",
    )
    for key, expected in CLOSED_FLAGS.items():
        _require(report.flags[key] is expected, 1, "schema", f"flag {key} is not {expected}")
    _require(report.flags["synthetic_surrogate"] is True, 1, "schema",
             "the synthetic_surrogate flag must be True")
    _require(report.flags["declared_synthetic_priors"] is True, 1, "schema",
             "the default reported priors must be the declared synthetic priors")
    _require(report.flags["fitted_posterior_used"] is False, 1, "schema",
             "the default report must not use a fitted posterior")
    _require(
        tuple(report.disabled_claims) == design.DISABLED_CLAIMS, 1, "schema",
        "the disabled-claim ledger changed",
    )
    counts = payload.get("counts", {})
    _require(
        counts.get("candidates") == report.n_candidates, 1, "schema",
        "serialized candidate count disagrees with the report",
    )
    _require(
        len(payload.get("ranked", [])) == len(report.ranked), 1, "schema",
        "serialized ranking length disagrees with the report",
    )
    serialized = json.dumps(payload, sort_keys=True)
    for marker in REAL_DATA_MARKERS:
        _require(marker not in serialized, 1, "schema", f"report leaks real-data marker {marker}")
    for marker in LOCAL_PATH_MARKERS:
        _require(marker not in serialized, 1, "schema", f"report leaks local path marker {marker!r}")
    _require(
        len(report.digest) == 64 and isinstance(report.digest, str), 1, "schema",
        "report digest is not a SHA-256 hex digest",
    )
    return {
        "schema_version": report.schema_version,
        "status": report.status.value,
        "report_digest": report.digest,
        "counts": dict(counts),
        "flag_count": len(report.flags),
    }


def _check_source_drift() -> dict[str, Any]:
    _require(
        tuple(design.DESIGN_ARMS) == tuple(model.ARM_IDS), 2, "source_drift",
        "the declared design arms drifted from stage_j_model ARM_IDS",
    )
    _require(len(design.DESIGN_ARMS) == 6, 2, "source_drift", "the declared arm count changed")
    for grid_id in ("seconds_80", "minutes_12"):
        declared = model.declared_grid(grid_id)
        _require(
            tuple(design.DESIGN_GRIDS[grid_id]) == tuple(declared.time_points_s), 2,
            "source_drift", f"the declared grid {grid_id} drifted from stage_j_model",
        )
    _require(
        tuple(design.DESIGN_GRIDS["baseline_only"]) == (0.0,), 2, "source_drift",
        "the declared baseline-only negative-control grid changed",
    )
    for panel_id, observables in design.DESIGN_PANELS.items():
        _require(bool(observables), 2, "source_drift", f"the declared panel {panel_id} is empty")
        _require(
            set(observables) <= set(model.OBSERVABLE_IDS), 2, "source_drift",
            f"the declared panel {panel_id} names an unregistered observable",
        )
    _require(
        tuple(design.DESIGN_REPLICATES) == (1, 2, 3), 2, "source_drift",
        "the declared replicate counts changed",
    )
    _require(
        design.default_search_config().seed == model.ROOT_SEED, 2, "source_drift",
        "the design root seed drifted from the declared Stage J root seed",
    )
    public = tuple(getattr(design, "__all__", ()))
    _require(len(public) >= 30, 2, "source_drift", "the design public API shrank unexpectedly")
    for name in public:
        _require(hasattr(design, name), 2, "source_drift", f"missing public design name {name!r}")
    _require(design.SURROGATE_ID == SURROGATE_ID, 2, "source_drift", "surrogate identity changed")
    for path in (DESIGN_MODULE_PATH, VERIFIER_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        offending = sorted(imported & FORBIDDEN_IMPORTS)
        _require(
            not offending, 2, "source_drift",
            f"{path.name} imports a network/process client: {offending}",
        )
    return {
        "arms": len(design.DESIGN_ARMS),
        "grids": len(design.DESIGN_GRID_IDS),
        "panels": len(design.DESIGN_PANEL_IDS),
        "replicates": list(design.DESIGN_REPLICATES),
        "public_names": len(public),
        "surrogate": design.SURROGATE_ID,
    }


def _check_ranking(
    report: design.JDesignReport,
    replay: design.JDesignReport,
) -> dict[str, Any]:
    _require(report.best_design is not None, 3, "ranking", "no discriminative design was ranked")
    best_id = report.best_design.design.design_id
    _require(
        best_id in STABLE_BEST_IDS, 3, "ranking",
        f"best design {best_id!r} is not a declared full-panel stimulated design",
    )
    scores = {score.design.design_id: score for score in report.scores}
    for design_id in REQUIRED_NEGATIVE_CONTROL_IDS:
        _require(design_id in scores, 3, "ranking", f"missing negative-control design {design_id}")
        _require(
            float(scores[best_id].expected_information_gain)
            > float(scores[design_id].expected_information_gain) + 10.0 * ZERO_GAIN_TOLERANCE,
            3, "ranking", f"the best design gain does not separate from {design_id}",
        )
    _require(
        tuple(report.negative_control_ids()) == tuple(
            score.design.design_id for score in report.negative_controls
        ),
        3, "ranking", "the negative-control ledger is inconsistent",
    )
    stability = report.ranking_stability
    _require(bool(stability.get("enabled")), 3, "ranking", "the ranking-stability ledger is missing")
    _require(int(stability["top_k_overlap"]) >= 2, 3, "ranking",
             "the independent-seed top-k design set is unstable")
    _require(float(stability["spearman"]) >= 0.8, 3, "ranking",
             "the independent-seed rank correlation is below the declared threshold")
    _require(
        report.ranked_ids() == replay.ranked_ids(), 3, "ranking",
        "the deterministic replay changed the ranking",
    )
    _require(
        float(report.best_design.expected_information_gain)
        <= float(report.best_design.upper_bound_nats) + 1e-9,
        3, "ranking", "the best design EIG exceeds the entropy bound",
    )
    return {
        "best_design": best_id,
        "best_eig_nats": float(report.best_design.expected_information_gain),
        "upper_bound_nats": float(report.upper_bound_nats),
        "top_k_overlap": int(stability["top_k_overlap"]),
        "spearman": float(stability["spearman"]),
        "ranked_designs": list(report.ranked_ids()),
    }


def _check_negative_controls() -> dict[str, Any]:
    configuration = design.smoke_search_config()
    informative_design = design.j_design(
        "u_smoke_informative", arm="egf_20", grid_id="minutes_12", panel_id="rABC",
    )
    collapsed = design.JPriorConfig(
        rate_relative_uncertainty=0.0,
        coefficient_upper={"J-M1": 0.0, "J-M2": 0.0, "J-M3": 0.0},
        efficacy_low={"q_mek": 0.08, "q_erk": 0.10},
        efficacy_high={"q_mek": 0.08, "q_erk": 0.10},
    )
    collapsed_score = design.estimate_expected_information_gain(
        design.j_mechanism_models(prior_config=collapsed), informative_design, configuration,
    )
    _require(
        float(collapsed_score.expected_information_gain) <= ZERO_GAIN_TOLERANCE, 4,
        "negative_controls",
        "identical candidate mechanisms still estimate a positive EIG",
    )
    _require(
        collapsed_score.status is design.DesignStatus.NOT_DISCRIMINATING, 4,
        "negative_controls", "identical candidate mechanisms are not NOT_DISCRIMINATING",
    )
    near_equivalent = design.JPriorConfig(
        rate_relative_uncertainty=0.0,
        coefficient_upper={"J-M1": 1e-3, "J-M2": 0.0, "J-M3": 0.0},
        efficacy_low={"q_mek": 0.08, "q_erk": 0.10},
        efficacy_high={"q_mek": 0.08, "q_erk": 0.10},
    )
    near_score = design.estimate_expected_information_gain(
        design.j_mechanism_models(
            prior_config=near_equivalent, mechanism_ids=("J-M0", "J-M1"),
        ),
        informative_design, configuration,
    )
    _require(
        float(near_score.expected_information_gain) <= ZERO_GAIN_TOLERANCE, 4,
        "negative_controls",
        "a near-equivalent mechanism pair exceeds the declared zero-gain threshold",
    )
    # The negative-control designs must be exactly zero-gain against the full
    # declared candidate set, not merely small.
    scheduling = {}
    for design_id in sorted(REQUIRED_NEGATIVE_CONTROL_IDS):
        candidate = design.j_design(
            design_id,
            arm="vehicle" if design_id == "u_vehicle_only" else "egf_20",
            grid_id="minutes_12" if design_id == "u_vehicle_only" else "baseline_only",
            panel_id="rABC",
            replicates=1 if design_id == "u_vehicle_only" else 2,
        )
        score = design.estimate_expected_information_gain(
            design.j_mechanism_models(), candidate, configuration,
        )
        _require(
            float(score.expected_information_gain) <= ZERO_GAIN_TOLERANCE, 4,
            "negative_controls", f"non-discriminating schedule {design_id} estimated positive gain",
        )
        _require(
            score.status is design.DesignStatus.NOT_DISCRIMINATING, 4,
            "negative_controls", f"schedule {design_id} is not NOT_DISCRIMINATING",
        )
        scheduling[design_id] = float(score.expected_information_gain)
    return {
        "collapsed_prior_eig_nats": float(collapsed_score.expected_information_gain),
        "near_equivalent_eig_nats": float(near_score.expected_information_gain),
        "zero_gain_threshold_nats": ZERO_GAIN_TOLERANCE,
        "schedules": scheduling,
    }


def _check_cost_budget(report: design.JDesignReport) -> dict[str, Any]:
    expected_over_budget = set(REQUIRED_INFEASIBLE_IDS)
    _require(
        set(report.infeasible_ids()) == expected_over_budget, 5, "cost_budget",
        f"the reported over-budget designs are not {sorted(expected_over_budget)}",
    )
    scores = {score.design.design_id: score for score in report.scores}
    for design_id in expected_over_budget:
        score = scores[design_id]
        _require(score.status is design.DesignStatus.NOT_TESTABLE, 5, "cost_budget",
                 f"over-budget design {design_id} is not NOT_TESTABLE")
        _require(score.feasible is False, 5, "cost_budget",
                 f"over-budget design {design_id} is marked feasible")
        _require(score.expected_information_gain is None, 5, "cost_budget",
                 f"over-budget design {design_id} was scored")
        _require(design_id not in set(report.ranked_ids()), 5, "cost_budget",
                 f"over-budget design {design_id} entered the ranking")
    boundary = scores.get("u_min_rABC_rep2")
    _require(boundary is not None and boundary.feasible, 5, "cost_budget",
             "the budget-boundary design is not reported feasible")
    _require(
        design.j_design_cost(boundary.design).feasible, 5, "cost_budget",
        "the budget-boundary cost breakdown disagrees with the report",
    )
    for score in report.scores:
        breakdown = design.j_design_cost(score.design)
        _require(
            abs(float(breakdown.total) - float(score.cost)) <= 1e-9, 5, "cost_budget",
            f"cost breakdown of {score.design.design_id} disagrees with the score",
        )
        _require(
            breakdown.feasible == score.feasible, 5, "cost_budget",
            f"feasibility of {score.design.design_id} disagrees with the score",
        )
    feasible = [score for score in report.scores if score.feasible]
    frontier = set(report.pareto_frontier)
    _require(bool(frontier), 5, "cost_budget", "the Pareto frontier is empty")
    _require(
        frontier <= {score.design.design_id for score in feasible}, 5, "cost_budget",
        "the Pareto frontier contains an infeasible design",
    )
    for candidate in feasible:
        if candidate.design.design_id in frontier:
            continue
        dominated = any(
            float(other.expected_information_gain) >= float(candidate.expected_information_gain) - 1e-12
            and float(other.cost) <= float(candidate.cost) + 1e-12
            and (
                float(other.expected_information_gain) > float(candidate.expected_information_gain) + 1e-12
                or float(other.cost) < float(candidate.cost) - 1e-12
            )
            for other in feasible
        )
        _require(dominated, 5, "cost_budget",
                 f"design {candidate.design.design_id} is missing from the Pareto frontier")
    frontier_costs = [
        next(score.cost for score in report.scores if score.design.design_id == design_id)
        for design_id in report.pareto_frontier
    ]
    _require(
        frontier_costs == sorted(frontier_costs), 5, "cost_budget",
        "the Pareto frontier is not ordered by abstract cost",
    )
    _require(
        set(report.rejected_ids()) == set(REQUIRED_REJECTED_IDS), 5, "cost_budget",
        "the unauthorized designs were not rejected with declared reasons",
    )
    return {
        "infeasible": sorted(expected_over_budget),
        "boundary_design": "u_min_rABC_rep2",
        "boundary_cost": float(boundary.cost),
        "budget": float(boundary.cost_budget),
        "pareto_frontier": list(report.pareto_frontier),
        "rejected": sorted(report.rejected_ids()),
    }


def _check_provenance(report: design.JDesignReport, payload: dict[str, Any]) -> dict[str, Any]:
    for key, expected in CLOSED_FLAGS.items():
        _require(report.flags[key] is expected, 6, "provenance", f"flag {key} opened")
    assumptions = dict(report.assumptions)
    for key in ("real_experiment_executed", "real_measured_data_used",
                "real_data_admission_evaluated", "network_used", "device_connected"):
        _require(assumptions.get(key) is False, 6, "provenance",
                 f"assumption ledger opened {key}")
    _require(assumptions.get("fitted_posterior_used") is False, 6, "provenance",
             "the default report claims a fitted posterior")
    _require(
        assumptions.get("posterior_source") == "declared_synthetic_prior", 6, "provenance",
        "the default report posterior source is not the declared synthetic prior",
    )
    surrogate = assumptions.get("surrogate", {})
    _require(surrogate.get("synthetic_surrogate") is True, 6, "provenance",
             "the surrogate is not labelled synthetic")
    _require(surrogate.get("censoring_simulated") is False, 6, "provenance",
             "the surrogate unexpectedly claims to simulate censoring")
    # The declared flag names intentionally mention execution; only the values
    # matter, and they are already checked above.
    return {
        "flags": dict(report.flags),
        "posterior_source": assumptions.get("posterior_source"),
        "surrogate": surrogate.get("surrogate_id"),
        "disabled_claims": list(report.disabled_claims),
    }


def _check_replay(
    report: design.JDesignReport,
    replay: design.JDesignReport,
    payload: dict[str, Any],
    replay_payload: dict[str, Any],
) -> dict[str, Any]:
    _require(report.digest == replay.digest, 7, "replay", "report digests differ between runs")
    _require(
        json.dumps(payload, sort_keys=True) == json.dumps(replay_payload, sort_keys=True),
        7, "replay", "serialized report evidence differs between runs",
    )
    return {
        "digest": report.digest,
        "replay_digest": replay.digest,
        "payload_sha256": hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }


def run_synthetic_smoke() -> tuple[dict[str, Any], int]:
    """Run the Stage J-5 offline smoke verification and return ``(payload, exit)``."""

    checks: dict[str, dict[str, Any]] = {}
    numbers: dict[str, Any] = {}
    try:
        configuration = design.smoke_search_config()
        report = design.run_synthetic_design_report(
            config=configuration, include_sensitivity=False, include_stability=True,
        )
        replay = design.run_synthetic_design_report(
            config=configuration, include_sensitivity=False, include_stability=True,
        )
        payload = report.to_dict()
        replay_payload = replay.to_dict()

        numbers["schema"] = _check_schema(report, payload)
        checks["schema"] = {"status": "PASS", "exit_code_on_failure": 1}
        numbers["source_drift"] = _check_source_drift()
        checks["source_drift"] = {"status": "PASS", "exit_code_on_failure": 2}
        numbers["ranking"] = _check_ranking(report, replay)
        checks["ranking"] = {"status": "PASS", "exit_code_on_failure": 3}
        numbers["negative_controls"] = _check_negative_controls()
        checks["negative_controls"] = {"status": "PASS", "exit_code_on_failure": 4}
        numbers["cost_budget"] = _check_cost_budget(report)
        checks["cost_budget"] = {"status": "PASS", "exit_code_on_failure": 5}
        numbers["provenance"] = _check_provenance(report, payload)
        checks["provenance"] = {"status": "PASS", "exit_code_on_failure": 6}
        numbers["replay"] = _check_replay(report, replay, payload, replay_payload)
        checks["replay"] = {"status": "PASS", "exit_code_on_failure": 7}
    except CheckFailure as failure:
        checks[failure.group] = {
            "status": "FAIL",
            "exit_code_on_failure": failure.code,
            "message": failure.message,
        }
        return {
            "schema": REPORT_SCHEMA,
            "verifier": "tools/verify/verify_stage_j_design.py",
            "mode": "synthetic-smoke",
            "status": "FAIL",
            "checks": checks,
            "numbers": numbers,
            "exit_code": failure.code,
            "message": failure.message,
        }, failure.code
    except ContractError as error:
        checks["schema"] = {
            "status": "FAIL",
            "exit_code_on_failure": 1,
            "message": str(error),
        }
        return {
            "schema": REPORT_SCHEMA,
            "verifier": "tools/verify/verify_stage_j_design.py",
            "mode": "synthetic-smoke",
            "status": "FAIL",
            "checks": checks,
            "numbers": numbers,
            "exit_code": 1,
            "message": str(error),
        }, 1
    return {
        "schema": REPORT_SCHEMA,
        "verifier": "tools/verify/verify_stage_j_design.py",
        "mode": "synthetic-smoke",
        "status": "PASS",
        "checks": checks,
        "numbers": numbers,
        "exit_code": 0,
        "notes": [
            "synthetic simulation-only design smoke; no real experiment, network or device",
            "the reported ranking is a conditional Monte Carlo planning result, not a mechanism claim",
        ],
    }, 0


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage J-5 simulation-only design verification",
        "",
        f"- verifier: `{payload['verifier']}`",
        f"- mode: `{payload['mode']}`",
        f"- status: **{payload['status']}** (exit {payload['exit_code']})",
        "",
        "## Checks",
        "",
        "| check | status | failure exit |",
        "|---|---|---|",
    ]
    for name, check in payload["checks"].items():
        lines.append(f"| {name} | {check['status']} | {check['exit_code_on_failure']} |")
    numbers = payload.get("numbers", {})
    if "ranking" in numbers:
        ranking = numbers["ranking"]
        lines += [
            "",
            "## Ranking",
            "",
            f"- best design: `{ranking['best_design']}`",
            f"- best EIG: {ranking['best_eig_nats']:.4f} nats "
            f"(entropy bound {ranking['upper_bound_nats']:.4f})",
            f"- top-k overlap: {ranking['top_k_overlap']}, "
            f"independent-seed Spearman: {ranking['spearman']:.4f}",
        ]
    if "negative_controls" in numbers:
        controls = numbers["negative_controls"]
        lines += [
            "",
            "## Negative controls",
            "",
            f"- collapsed-prior EIG: {controls['collapsed_prior_eig_nats']:.6f} nats",
            f"- near-equivalent EIG: {controls['near_equivalent_eig_nats']:.6f} nats",
            f"- declared zero-gain threshold: {controls['zero_gain_threshold_nats']:.3f} nats",
        ]
        for design_id, value in controls["schedules"].items():
            lines.append(f"- `{design_id}`: {value:.6f} nats")
    if "cost_budget" in numbers:
        costs = numbers["cost_budget"]
        lines += [
            "",
            "## Cost and budget",
            "",
            f"- over budget: {', '.join(f'`{item}`' for item in costs['infeasible'])}",
            f"- budget-boundary design: `{costs['boundary_design']}` "
            f"cost {costs['boundary_cost']:.3f} / budget {costs['budget']:.3f}",
            f"- Pareto frontier: {', '.join(f'`{item}`' for item in costs['pareto_frontier'])}",
            f"- rejected (unauthorized): {', '.join(f'`{item}`' for item in costs['rejected'])}",
        ]
    lines += [
        "",
        "## Boundary",
        "",
        "No real experiment is executed, no network or device is contacted and no "
        "mechanism/admission claim is made.  Every number is synthetic design output.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Offline deterministic verifier for the Stage J-5 simulation-only "
            "active-design package."
        ),
    )
    parser.add_argument(
        "--synthetic-smoke", action="store_true",
        help="run the offline synthetic design smoke (the only supported mode)",
    )
    parser.add_argument("--json", type=Path, default=None, help="write the JSON evidence here")
    parser.add_argument("--markdown", type=Path, default=None, help="write a Markdown summary here")
    arguments = parser.parse_args(argv)
    if not arguments.synthetic_smoke:
        parser.print_help()
        print("\nerror: only --synthetic-smoke is supported (offline, deterministic)", file=sys.stderr)
        return 2
    payload, code = run_synthetic_smoke()
    text = json.dumps(payload, indent=2, sort_keys=True)
    print(text)
    if arguments.json is not None:
        arguments.json.parent.mkdir(parents=True, exist_ok=True)
        arguments.json.write_text(text + "\n", encoding="utf-8")
    if arguments.markdown is not None:
        arguments.markdown.parent.mkdir(parents=True, exist_ok=True)
        arguments.markdown.write_text(_markdown(payload), encoding="utf-8")
    if payload["status"] == "PASS":
        print(
            "Stage J-5 synthetic-smoke: PASS "
            f"(best design {payload['numbers']['ranking']['best_design']}, "
            f"exit {code})",
            file=sys.stderr,
        )
    else:
        print(f"Stage J-5 synthetic-smoke: FAIL (exit {code}): {payload.get('message')}", file=sys.stderr)
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
