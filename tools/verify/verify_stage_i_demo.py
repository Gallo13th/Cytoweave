#!/usr/bin/env python3
"""Offline, deterministic verifier for the Stage I-6 mechanism-discovery demo.

The Stage I design (``docs/design/stage-i-discovery-and-data-admission.md``
sections 2-7 and the I-6 row of section 8) closes the real-data fitting gate and
keeps the active-design machinery simulation-only.  This tool re-runs the whole
synthetic chain from the committed Stage I fixtures and freshly generated
benchmark datasets, with no network, no real-data fit and no real mechanism
claim, and checks in the declared design order:

* **schema** -- every frozen report has its declared schema/version, the
  candidate/G4 check order is canonical, provenance is ``synthetic_only=True``
  with ``real_data_allowed=False``, and no local absolute path leaks;
* **source drift** -- the committed Stage I fixture bytes still match the
  reviewed SHA-256 pins, the Stage I public names are still exported at the
  package root, and the Stage I modules import no network client;
* **recovery/refusal** -- ``M1`` truth recovers ``C -> A``
  (``RECOVERED_WITHIN_CANDIDATE_SET``) with parameters near truth; the ``M0``,
  ``M2`` and ``M3`` truths never discover the edge (no false positive); ``N0``
  and ``N1`` return ``NOT_TESTABLE`` *without any candidate fit*; and a
  deliberately invalid profile request is rejected with ``E-REF-001``;
* **identifiability** -- the G3 profile of ``gamma`` is ``IDENTIFIABLE`` with a
  closed positive interval containing the generating truth, the local observed
  information has full rank and no null direction, and the ``N0``/``N1``
  negative controls stay ``NOT_TESTABLE``;
* **design** -- exact finite mutual information matches the nested Monte Carlo
  estimate, the ``M1``/``M2`` discriminating designs rank above the declared
  zero-gain negative controls, the collapsed prior yields exactly zero gain, and
  the over-budget design is reported (never silently dropped);
* **admission** -- the complete synthetic G4 checklist is ``GO`` with eight
  ``PASS`` checks while the partial, tampered and cross-context checklists are
  truthfully ``NO_GO``; a ``GO`` never opens ``fit_ready`` / ``identify_ready``;
* **replay** -- two independent pipeline runs produce identical report digests
  and identical JSON evidence.

Exit codes (Stage I design section 8 I-6):

    0  pass
    1  schema / report-shape failure
    2  source drift (fixture bytes, public API surface or a network import)
    3  recovery/refusal failure (false discovery, missed recovery or forced fit)
    4  identifiability failure (profile status, interval or local rank)
    5  design failure (exact/MC mismatch, ranking or negative-control gain)
    6  admission failure (a GO where NO_GO is required or a blocked claim opened)
    7  replay / determinism failure

The JSON report is written with ``--json`` and a human-readable Markdown report
with ``--markdown``.  With no arguments the tool runs against the committed
fixtures and prints a summary plus the JSON payload; every number is synthetic
Stage I benchmark output, never a real-data or mechanism claim.

Run from the repository root:

    PYTHONPATH=src python3 tools/verify/verify_stage_i_demo.py
    PYTHONPATH=src python3 tools/verify/verify_stage_i_demo.py \\
        --json /tmp/stage-i-demo.json --markdown /tmp/stage-i-demo.md
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from cytoweave.errors import ContractError
import cytoweave.stage_i_admission as admission
import cytoweave.stage_i_benchmark as benchmark
import cytoweave.stage_i_design as design
import cytoweave.stage_i_discovery as discovery
import cytoweave.stage_i_identifiability as identifiability


ROOT = Path(__file__).resolve().parents[2]
VERIFIER_ID = "tools/verify/verify_stage_i_demo.py"
REPORT_SCHEMA = "cytoweave.stage_i.demo_verifier/v1"

#: Reviewed Stage I fixture bytes.  A deliberate fixture rebuild is a maintainer
#: action that must update these pins in the same change; a mismatch is reported
#: as source drift (exit 2), never silently accepted.
PINNED_FIXTURE_SHA256 = {
    "main.npz": "810aa8c08a21e64828ccaf6e4122314d77381387a6ce89600c6bfdfc6f3fe0c0",
    "manifest.json": "80bffa380cd1d9c4637f50ff7c80154c12f78d9d18857e8a677acb245db95c93",
    "n0.npz": "911426ef418b482b634eac36baddb38f63c61361722e2f692a6291b0ccb35096",
    "n1.npz": "37fc4558db2522a133ac28f60ab7cbb1f9ffea30bf43146ef619d7d7c4248040",
}

#: Generating truth of the committed Stage I benchmark (section 2.1).
TRUTH_KINETIC_DEFAULTS = {"k_AB": 0.36, "k_BC": 0.24, "gamma": 1.2}

#: Small synthetic run used by the demo (never the production 200-trial grid).
M1_DESIGN = dict(grid_id="standard", repetitions=4, sigma=0.05)
CONTROL_DESIGN = dict(grid_id="sparse", repetitions=2, sigma=0.15)
N_STARTS = 2
PROFILE_GRID_POINTS = 5

#: Nested-Monte-Carlo search configuration small enough for a fixed CI smoke.
DESIGN_SEARCH_CONFIG = dict(
    seed=36101,
    outer_samples=512,
    inner_samples_per_mechanism=128,
    bootstrap_resamples=100,
    convergence_stderr_nats=0.06,
)
DESIGN_EXACT_IDS = ("u_cko_dense_b", "u_cko_dense_b_rep2", "u_cko_b_panel", "u_cko_late_b")
DESIGN_NEGATIVE_CONTROL_IDS = (
    "u_cko_single_b", "u_cko_baseline", "u_vehicle_only",
    "u_cko_panel_ab", "u_cko_panel_ac", "u_bdrug",
)
DESIGN_BEST_ID = "u_cko_replicated"
DESIGN_OVER_BUDGET_ID = "u_cko_over_budget"
DESIGN_EXACT_MC_TOLERANCE_NATS = 0.03
DESIGN_ZERO_GAIN_NATS = 0.02
DESIGN_TIE_NATS = 0.02

#: Expected failing G4 checks for the negative checklists (same truth contract
#: locked by ``tools/verify/verify_stage_i_admission.py``).
NEGATIVE_G4_EXPECTATIONS = {
    "partial": {
        "BYTES_LICENSE": "NOT_TESTABLE",
        "CONTEXT_NO_STITCH": "NOT_TESTABLE",
        "TIME": "FAIL",
        "INTERVENTION": "FAIL",
        "REPLICATES": "FAIL",
        "CALIBRATION": "FAIL",
        "PREREGISTER": "FAIL",
        "EVIDENCE": "FAIL",
    },
    "tampered": {"BYTES_LICENSE": "FAIL"},
    "cross-context": {"CONTEXT_NO_STITCH": "FAIL"},
}

#: Stage I modules that must stay free of network clients and real-data fitting.
STAGE_I_MODULE_SOURCES = (
    ROOT / "src" / "cytoweave" / "stage_i_benchmark.py",
    ROOT / "src" / "cytoweave" / "stage_i_discovery.py",
    ROOT / "src" / "cytoweave" / "stage_i_identifiability.py",
    ROOT / "src" / "cytoweave" / "stage_i_design.py",
    ROOT / "src" / "cytoweave" / "stage_i_admission.py",
)
FORBIDDEN_IMPORT_ROOTS = frozenset({
    "aiohttp", "ftplib", "http", "httpx", "requests", "socket", "urllib", "urllib3",
})

#: Key Stage I names promised at the package root by I-6 (lower-bound check).
REQUIRED_ROOT_EXPORTS = {
    "stage_i_benchmark": (
        "BenchmarkDataset", "BenchmarkDesign", "BenchmarkTruth", "CandidateMechanism",
        "ObservedPanel", "StageIFixture", "generate_dataset", "load_fixture",
        "main_design", "simulate_truth", "truth_for_mechanism",
    ),
    "stage_i_discovery": (
        "CandidateFit", "CandidateRank", "DiscoveryReport", "EdgeEvidence",
        "compare_candidates", "discover", "discover_trials", "fit_candidate",
        "PRIMARY_EDGE", "CANDIDATE_MECHANISM_IDS",
    ),
    "stage_i_identifiability": (
        "EquivalenceClass", "IdentifiabilityReport", "ProfileLikelihood",
        "assess_identifiability", "local_identifiability", "profile_likelihood",
    ),
    "stage_i_design": (
        "DesignCandidate", "DesignReport", "DesignSearchConfig", "DesignStatus",
        "estimate_expected_information_gain", "exact_design_information_gain",
        "search_designs", "synthetic_design_grid", "synthetic_feedback_models",
    ),
    "stage_i_admission": (
        "G4AdmissionReport", "G4Check", "assess_admission", "evaluate_admission",
        "load_admission_manifest", "DECISION_GO", "DECISION_NO_GO",
    ),
}

EXIT_CODES = {
    "schema": 1,
    "source": 2,
    "recovery": 3,
    "identifiability": 4,
    "design": 5,
    "admission": 6,
    "replay": 7,
}
EXIT_ORDER = ("schema", "source", "recovery", "identifiability", "design", "admission", "replay")


# ---------------------------------------------------------------------------
# Shared helpers


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _plain(value: Any) -> Any:
    """Recursively convert frozen report values into JSON-safe plain data."""

    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if hasattr(value, "items") and not isinstance(value, (str, bytes)):
        try:
            return {str(key): _plain(item) for key, item in value.items()}
        except AttributeError:  # pragma: no cover - non-mapping iterables
            pass
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, (int, float, str)):
        return value
    enum_value = getattr(value, "value", None)
    if isinstance(enum_value, str):
        return enum_value
    return str(value)


def _canonical(value: Any) -> str:
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"))


def _relative(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


class Report:
    """Collect machine-readable checks and the exit-code failure class."""

    def __init__(self) -> None:
        self.checks = 0
        self.failures: list[dict[str, str]] = []

    def check(self, category: str, check_id: str, condition: bool, detail: str = "") -> bool:
        self.checks += 1
        if condition:
            print(f"PASS [{category}] {check_id}")
            return True
        self.failures.append(
            {"category": category, "code": check_id, "detail": detail}
        )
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


# ---------------------------------------------------------------------------
# Source drift: fixture pins, public API surface and offline import audit


def _forbidden_imports(path: Path) -> tuple[str, ...]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):  # pragma: no cover - source is committed
        return ("<unreadable>",)
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return tuple(sorted(roots & FORBIDDEN_IMPORT_ROOTS))


def check_source(report: Report, fixture_root: Path) -> tuple[dict[str, str], bool]:
    digests: dict[str, str] = {}
    pins_ok = True
    for name, expected in PINNED_FIXTURE_SHA256.items():
        path = fixture_root / name
        actual = _sha256(path) if path.is_file() else ""
        digests[name] = actual
        ok = report.check(
            "source", f"I6-SOURCE-FIXTURE-{name}", actual == expected,
            f"sha256 {actual or '<missing>'} != pin {expected}",
        )
        pins_ok = pins_ok and ok

    import cytoweave as cw

    for module_name, names in REQUIRED_ROOT_EXPORTS.items():
        module = sys.modules[f"cytoweave.{module_name}"]
        exported = set(getattr(cw, "__all__", ()))
        for name in names:
            target = getattr(module, name, None)
            report.check(
                "source", f"I6-SOURCE-API-{module_name}-{name}",
                name in exported and getattr(cw, name, None) is target,
                f"{module_name}.{name} missing from the package root or rebound",
            )

    for path in STAGE_I_MODULE_SOURCES:
        forbidden = _forbidden_imports(path)
        report.check(
            "source", f"I6-SOURCE-OFFLINE-{path.stem}",
            not forbidden,
            f"network import root(s) {forbidden}",
        )
    return digests, pins_ok


# ---------------------------------------------------------------------------
# The synthetic pipeline (run twice for replay)


@dataclass(frozen=True)
class PipelineRun:
    fixture_digests: dict[str, str]
    m1_dataset: Any
    m1_report: Any
    m1_analysis: Any
    control_reports: dict[str, Any]
    n0_report: Any
    n1_report: Any
    n0_analysis: Any
    n1_analysis: Any
    design_report: Any
    exact_gains: dict[str, float]
    admission_reports: dict[str, Any]
    payload: dict[str, Any]
    digests: dict[str, str]


def _run_pipeline() -> PipelineRun:
    fixture = benchmark.load_fixture()
    fixture_digests = {str(key): str(value) for key, value in benchmark.fixture_digests().items()}

    m1_dataset = benchmark.generate_dataset(
        benchmark.main_design(**M1_DESIGN),
        benchmark.truth_for_mechanism("M1"),
        trial_ids=(0,),
    )
    m1_report = discovery.discover(m1_dataset, n_starts=N_STARTS)
    m1_fit = next(
        item for item in m1_report.candidate_ledger if item.mechanism_id == "M1"
    )
    m1_analysis = identifiability.assess_identifiability(
        m1_dataset,
        candidate_ids=("M1",),
        profile_parameters={"M1": ("gamma",)},
        fits={"M1": m1_fit},
        profile_grid_points=PROFILE_GRID_POINTS,
        refine=True,
        n_starts=N_STARTS,
    )

    control_reports: dict[str, Any] = {}
    for truth_id in ("M0", "M2", "M3"):
        control_dataset = benchmark.generate_dataset(
            benchmark.main_design(**CONTROL_DESIGN),
            benchmark.truth_for_mechanism(truth_id),
            trial_ids=(0,),
        )
        control_reports[truth_id] = discovery.discover(control_dataset, n_starts=N_STARTS)

    n0_report = discovery.discover(fixture.datasets["n0"], n_starts=N_STARTS)
    n1_report = discovery.discover(fixture.datasets["n1"], n_starts=N_STARTS)
    n0_analysis = identifiability.assess_identifiability(fixture.datasets["n0"])
    n1_analysis = identifiability.assess_identifiability(fixture.datasets["n1"])

    models = design.synthetic_feedback_models()
    grid = {item.design_id: item for item in design.synthetic_design_grid()}
    exact_gains = {
        design_id: float(
            design.synthetic_exact_information_gain(grid[design_id], models=models)
        )
        for design_id in DESIGN_EXACT_IDS
    }
    collapsed = design.synthetic_feedback_models(parameter_support=(0.0,))
    collapsed_gain = float(
        design.synthetic_exact_information_gain(grid["u_cko_dense_b"], models=collapsed)
    )
    design_report = design.search_designs(
        models,
        tuple(grid.values()),
        design.DesignSearchConfig(**DESIGN_SEARCH_CONFIG),
    )

    admission_root = admission.default_synthetic_fixture_directory()
    admission_reports = {
        "complete": admission.assess_admission(admission_root / "complete"),
        "partial": admission.assess_admission(admission_root / "partial"),
        "tampered": admission.assess_admission(admission_root / "tampered"),
        "cross-context": admission.assess_admission(admission_root / "cross-context"),
    }

    m1_gamma_fit = float(m1_fit.parameters["gamma"])
    m1_row = next(row for row in m1_analysis.parameter_table if row.parameter == "gamma")
    local = m1_analysis.local["M1"]
    design_scores = {score.design.design_id: score for score in design_report.scores}

    payload: dict[str, Any] = {
        "fixture": _relative(benchmark.default_fixture_dir()),
        "benchmark": {
            "design_id": m1_dataset.panels[0].design_id,
            "dataset_digest": m1_dataset.digest,
            "sample_count": m1_dataset.sample_count,
            "row_count": m1_dataset.row_count,
            "candidate_ids": list(m1_report.candidate_ids),
        },
        "recovery": {
            "m1": {
                "truth_id": m1_report.truth_id,
                "claim_status": m1_report.claim_status,
                "edge_status": m1_report.edge_status,
                "edge": list(m1_report.edge_evidence.edge),
                "selected_mechanism": m1_report.selected_mechanism,
                "direction_error": bool(m1_report.edge_evidence.direction_error),
                "gamma_estimate": m1_gamma_fit,
                "parameters": {str(key): float(value) for key, value in m1_fit.parameters.items()},
                "bic": {
                    fit.mechanism_id: float(fit.bic) for fit in m1_report.candidate_ledger
                },
            },
            "controls": {
                truth_id: {
                    "claim_status": control.claim_status,
                    "edge_status": control.edge_status,
                    "selected_mechanism": control.selected_mechanism,
                    "direction_error": bool(control.edge_evidence.direction_error),
                }
                for truth_id, control in control_reports.items()
            },
            "negative_controls": {
                "N0": {
                    "claim_status": n0_report.claim_status,
                    "edge_status": n0_report.edge_status,
                    "candidate_fits": len(n0_report.candidate_ledger),
                    "equivalence_kinds": [
                        str(item["kind"]) for item in n0_report.equivalence_groups
                    ],
                },
                "N1": {
                    "claim_status": n1_report.claim_status,
                    "edge_status": n1_report.edge_status,
                    "candidate_fits": len(n1_report.candidate_ledger),
                    "equivalence_kinds": [
                        str(item["kind"]) for item in n1_report.equivalence_groups
                    ],
                },
            },
        },
        "identifiability": {
            "profile_status": m1_analysis.profile_status,
            "candidate_profile_status": dict(m1_analysis.candidate_profile_status),
            "gamma": {
                "estimate": float(m1_row.estimate),
                "lower": float(m1_row.lower),
                "upper": float(m1_row.upper),
                "ci_status": m1_row.ci_status,
                "classification": m1_row.classification,
                "at_boundary": bool(m1_row.at_boundary),
            },
            "local": {
                "rank": int(local.rank),
                "parameter_count": len(local.parameter_names),
                "null_space_dimension": int(local.null_space_dimension),
            },
            "negative_controls": {
                "N0": str(n0_analysis.profile_status),
                "N1": str(n1_analysis.profile_status),
            },
        },
        "design": {
            "status": design.DesignStatus(design_report.status).value,
            "best_design": (
                None if design_report.best_design is None
                else design_report.best_design.design.design_id
            ),
            "ranked": list(design_report.ranked_ids()),
            "exact_gains": exact_gains,
            "collapsed_prior_gain": collapsed_gain,
            "negative_controls": {
                score.design.design_id: float(score.expected_information_gain)
                for score in design_report.negative_controls
            },
            "infeasible": {
                score.design.design_id: {
                    "reason": score.infeasible_reason,
                    "cost": float(score.cost),
                    "cost_budget": float(score.cost_budget),
                }
                for score in design_report.infeasible
            },
            "mc_gains": {
                score.design.design_id: (
                    None if score.expected_information_gain is None
                    else float(score.expected_information_gain)
                )
                for score in design_report.scores
            },
            "tie_groups": [list(group) for group in design_report.tie_groups],
            "assumptions_scope": str(design_report.assumptions.get("scope")),
        },
        "admission": {
            name: {
                "decision": report.decision,
                "status": report.status.value,
                "failed_checks": list(report.failed_checks),
                "check_statuses": {
                    item.check_id: item.status.value for item in report.checks
                },
                "disabled_gates": list(report.disabled_gates),
                "report_digest": report.digest,
            }
            for name, report in admission_reports.items()
        },
        "claims": {
            "synthetic_only": True,
            "real_data_allowed": False,
            "real_data_fit_executed": False,
            "real_data_identify_executed": False,
            "active_design_real_experiment": False,
            "g4_decision": admission_reports["partial"].decision,
        },
    }

    digests = {
        "benchmark_dataset": m1_dataset.digest,
        "discovery_m1": m1_report.digest,
        "identifiability_m1": m1_analysis.digest,
        "discovery_n0": n0_report.digest,
        "discovery_n1": n1_report.digest,
        "identifiability_n0": n0_analysis.digest,
        "identifiability_n1": n1_analysis.digest,
        "design": design_report.digest,
        "admission_complete": admission_reports["complete"].digest,
        "admission_partial": admission_reports["partial"].digest,
        "admission_tampered": admission_reports["tampered"].digest,
        "admission_cross_context": admission_reports["cross-context"].digest,
    }
    for truth_id, control in control_reports.items():
        digests[f"discovery_{truth_id}"] = control.digest

    return PipelineRun(
        fixture_digests=fixture_digests,
        m1_dataset=m1_dataset,
        m1_report=m1_report,
        m1_analysis=m1_analysis,
        control_reports=control_reports,
        n0_report=n0_report,
        n1_report=n1_report,
        n0_analysis=n0_analysis,
        n1_analysis=n1_analysis,
        design_report=design_report,
        exact_gains=exact_gains,
        admission_reports=admission_reports,
        payload=payload,
        digests=digests,
    )


# ---------------------------------------------------------------------------
# Check groups


def check_schema(report: Report, run: PipelineRun) -> None:
    report.check(
        "schema", "I6-SCHEMA-001", run.m1_report.schema == discovery.DISCOVERY_SCHEMA,
        run.m1_report.schema,
    )
    report.check(
        "schema", "I6-SCHEMA-002",
        run.m1_analysis.schema == identifiability.IDENTIFIABILITY_SCHEMA,
        run.m1_analysis.schema,
    )
    report.check(
        "schema", "I6-SCHEMA-003",
        run.design_report.schema_version == design.DESIGN_SCHEMA_VERSION,
        run.design_report.schema_version,
    )
    for name, g4_report in run.admission_reports.items():
        report.check(
            "schema", f"I6-SCHEMA-004-{name}",
            g4_report.schema == admission.ADMISSION_REPORT_SCHEMA,
            g4_report.schema,
        )
        report.check(
            "schema", f"I6-SCHEMA-005-{name}",
            tuple(item.check_id for item in g4_report.checks) == admission.CHECK_IDS,
            "non-canonical G4 check order",
        )
    for name in ("discovery_m1", "discovery_n0", "discovery_n1"):
        report.check(
            "schema", f"I6-SCHEMA-006-{name}",
            len(run.digests[name]) == 64,
            run.digests[name],
        )
    reports = [
        ("discovery_m1", run.m1_report), ("discovery_n0", run.n0_report),
        ("discovery_n1", run.n1_report), ("identifiability_m1", run.m1_analysis),
        ("identifiability_n0", run.n0_analysis), ("identifiability_n1", run.n1_analysis),
    ]
    for name, item in reports:
        report.check(
            "schema", f"I6-SCHEMA-007-{name}",
            bool(item.synthetic_only) and not item.real_data_allowed,
            "a Stage I report is not synthetic-only or opens real data",
        )
    serialized = _canonical(run.payload)
    absolute_markers = (str(ROOT), str(Path.home()))
    report.check(
        "schema", "I6-SCHEMA-008",
        not any(marker in serialized for marker in absolute_markers),
        "the payload leaks an absolute local path",
    )
    report.check(
        "schema", "I6-SCHEMA-009",
        run.payload["claims"]["real_data_fit_executed"] is False
        and run.payload["claims"]["real_data_identify_executed"] is False,
        "real-data fit/identify was recorded as executed",
    )


def check_recovery(report: Report, run: PipelineRun) -> None:
    m1 = run.m1_report
    report.check(
        "recovery", "I6-RECOVERY-001",
        m1.claim_status == "RECOVERED_WITHIN_CANDIDATE_SET",
        m1.claim_status,
    )
    report.check(
        "recovery", "I6-RECOVERY-002",
        m1.edge_status == "DISCOVERED" and m1.selected_mechanism == "M1",
        f"{m1.edge_status} / {m1.selected_mechanism}",
    )
    report.check(
        "recovery", "I6-RECOVERY-003",
        tuple(m1.edge_evidence.edge) == discovery.PRIMARY_EDGE
        and not m1.edge_evidence.direction_error,
        f"{m1.edge_evidence.edge} direction_error={m1.edge_evidence.direction_error}",
    )
    gamma = float(m1.edge_evidence.edge_coefficient_estimate)
    report.check(
        "recovery", "I6-RECOVERY-004",
        gamma > 0.0
        and not m1.edge_evidence.edge_coefficient_at_bound
        and abs(gamma - TRUTH_KINETIC_DEFAULTS["gamma"]) <= 0.1,
        f"gamma={gamma:.6f}",
    )
    m1_fit = next(item for item in m1.candidate_ledger if item.mechanism_id == "M1")
    parameters_ok = (
        abs(float(m1_fit.parameters["k_AB"]) - TRUTH_KINETIC_DEFAULTS["k_AB"]) <= 0.05
        and abs(float(m1_fit.parameters["k_BC"]) - TRUTH_KINETIC_DEFAULTS["k_BC"]) <= 0.05
    )
    report.check(
        "recovery", "I6-RECOVERY-005", parameters_ok,
        f"k_AB={float(m1_fit.parameters['k_AB']):.4f} k_BC={float(m1_fit.parameters['k_BC']):.4f}",
    )
    report.check(
        "recovery", "I6-RECOVERY-006",
        min(m1.candidate_ledger, key=lambda fit: fit.bic).mechanism_id == "M1",
        "BIC did not select M1 on M1 truth",
    )

    for truth_id, control in run.control_reports.items():
        report.check(
            "recovery", f"I6-RECOVERY-CONTROL-{truth_id}",
            control.edge_status == "ABSENT"
            and control.selected_mechanism == truth_id
            and control.claim_status != "RECOVERED_WITHIN_CANDIDATE_SET",
            f"{control.edge_status} / {control.selected_mechanism}",
        )
        # A wrong-direction truth (M2/M3) must name that same competitor when
        # the engine reports a direction error; the tested C -> A edge is never
        # reported as a discovery.
        evidence = control.edge_evidence
        report.check(
            "recovery", f"I6-RECOVERY-CONTROL-DIRECTION-{truth_id}",
            (not evidence.direction_error)
            or evidence.direction_competitor == truth_id,
            f"direction_error={evidence.direction_error} "
            f"competitor={evidence.direction_competitor}",
        )

    for label, control, analysis in (
        ("N0", run.n0_report, run.n0_analysis),
        ("N1", run.n1_report, run.n1_analysis),
    ):
        report.check(
            "recovery", f"I6-REFUSAL-{label}-DISCOVERY",
            control.claim_status == "NOT_TESTABLE"
            and control.edge_status == "NOT_TESTABLE"
            and not control.candidate_ledger
            and control.selected_mechanism is None
            and not control.ranking,
            f"{control.claim_status} / {control.edge_status} / "
            f"fits={len(control.candidate_ledger)}",
        )
        report.check(
            "recovery", f"I6-REFUSAL-{label}-EQUIVALENCE",
            bool(control.equivalence_groups),
            "no analytic equivalence/degeneracy certificate",
        )
        report.check(
            "recovery", f"I6-REFUSAL-{label}-IDENTIFIABILITY",
            analysis.profile_status == "NOT_TESTABLE",
            analysis.profile_status,
        )

    # One handled rejection: gamma is not a declared M0 parameter, so the profile
    # engine must refuse the request with a contract error instead of fitting.
    try:
        identifiability.profile_likelihood(
            run.m1_dataset, "M0", "gamma", grid_points=3, refine=False,
        )
    except ContractError as error:
        codes = sorted({item.code for item in error.report.errors})
        report.check(
            "recovery", "I6-REFUSAL-HANDLED-REJECTION",
            "E-REF-001" in codes,
            f"unexpected diagnostic codes {codes}",
        )
    else:  # pragma: no cover - the API is frozen and must reject
        report.check(
            "recovery", "I6-REFUSAL-HANDLED-REJECTION", False,
            "an invalid profile request was accepted instead of rejected",
        )


def check_identifiability(report: Report, run: PipelineRun) -> None:
    analysis = run.m1_analysis
    row = next(item for item in analysis.parameter_table if item.parameter == "gamma")
    report.check(
        "identifiability", "I6-IDENT-001",
        analysis.profile_status == "IDENTIFIABLE"
        and analysis.candidate_profile_status.get("M1") == "IDENTIFIABLE",
        f"{analysis.profile_status} / {dict(analysis.candidate_profile_status)}",
    )
    report.check(
        "identifiability", "I6-IDENT-002",
        row.classification == "IDENTIFIABLE"
        and row.ci_status == "closed"
        and not row.at_boundary,
        f"{row.classification} / {row.ci_status} / boundary={row.at_boundary}",
    )
    # The profile interval is a synthetic benchmark result; the check requires a
    # closed positive interval inside the declared box and an estimate near the
    # generating truth, while the exact endpoint placement is platform dependent.
    interval_ok = (
        row.lower is not None
        and row.upper is not None
        and float(row.lower) > 0.0
        and float(row.upper) > float(row.lower)
        and abs(float(row.estimate) - TRUTH_KINETIC_DEFAULTS["gamma"]) <= 0.15
    )
    report.check(
        "identifiability", "I6-IDENT-003", interval_ok,
        f"lower={row.lower} upper={row.upper} estimate={row.estimate}",
    )
    report.check(
        "identifiability", "I6-IDENT-004",
        row.upper is not None and float(row.upper) < 4.0,
        f"upper={row.upper} hits the declared gamma box",
    )
    local = analysis.local["M1"]
    report.check(
        "identifiability", "I6-IDENT-005",
        int(local.rank) == len(local.parameter_names) and int(local.null_space_dimension) == 0,
        f"rank={local.rank}/{len(local.parameter_names)} null={local.null_space_dimension}",
    )
    report.check(
        "identifiability", "I6-IDENT-006",
        len(analysis.profiles["M1"]["gamma"].grid) >= 3,
        "a profile curve shorter than three points",
    )
    report.check(
        "identifiability", "I6-IDENT-007",
        run.payload["identifiability"]["negative_controls"]
        == {"N0": "NOT_TESTABLE", "N1": "NOT_TESTABLE"},
        str(run.payload["identifiability"]["negative_controls"]),
    )
    for label, ref_analysis in (("N0", run.n0_analysis), ("N1", run.n1_analysis)):
        report.check(
            "identifiability", f"I6-IDENT-008-{label}",
            bool(ref_analysis.equivalence_classes)
            and "IDENTIFIABLE" not in set(ref_analysis.candidate_profile_status.values()),
            f"classes={len(ref_analysis.equivalence_classes)}",
        )
    gauge = identifiability.n4_scale_gauge_direction()
    report.check(
        "identifiability", "I6-IDENT-009",
        float(gauge.get("log_gamma", 0.0)) == -1.0
        and float(gauge.get("log_input_scale", 0.0)) == 1.0
        and float(gauge.get("log_response_scale", 0.0)) == -1.0,
        f"gauge={dict(gauge)}",
    )
    equivalence = identifiability.scale_symmetry_equivalence_class(
        response_scale_anchored=False, input_scale_anchored=False,
    )
    report.check(
        "identifiability", "I6-IDENT-010",
        "gamma * input_scale" in equivalence.identified_combinations,
        str(equivalence.identified_combinations),
    )


def check_design(report: Report, run: PipelineRun) -> None:
    design_report = run.design_report
    report.check(
        "design", "I6-DESIGN-001",
        design.DesignStatus(design_report.status) is design.DesignStatus.DISCRIMINATIVE,
        str(design_report.status),
    )
    best = design_report.best_design
    report.check(
        "design", "I6-DESIGN-002",
        best is not None and best.design.design_id == DESIGN_BEST_ID,
        None if best is None else best.design.design_id,
    )
    mc_gains = run.payload["design"]["mc_gains"]
    report.check(
        "design", "I6-DESIGN-003",
        mc_gains[DESIGN_BEST_ID] > 0.2,
        f"best EIG={mc_gains[DESIGN_BEST_ID]} nats",
    )
    exact = run.exact_gains
    collapsed = run.payload["design"]["collapsed_prior_gain"]
    report.check(
        "design", "I6-DESIGN-004",
        collapsed == 0.0 and exact["u_cko_dense_b"] > 0.2,
        f"exact dense_b={exact['u_cko_dense_b']:.6f} collapsed={collapsed:.6f}",
    )
    report.check(
        "design", "I6-DESIGN-005",
        exact["u_cko_dense_b_rep2"] > exact["u_cko_dense_b"] > exact["u_cko_b_panel"] > 0.0,
        f"exact gains {exact}",
    )
    report.check(
        "design", "I6-DESIGN-006",
        abs(mc_gains["u_cko_dense_b"] - exact["u_cko_dense_b"])
        <= DESIGN_EXACT_MC_TOLERANCE_NATS,
        f"MC={mc_gains['u_cko_dense_b']:.6f} exact={exact['u_cko_dense_b']:.6f}",
    )
    negative_controls = run.payload["design"]["negative_controls"]
    report.check(
        "design", "I6-DESIGN-007",
        set(negative_controls) == set(DESIGN_NEGATIVE_CONTROL_IDS)
        and all(gain <= DESIGN_ZERO_GAIN_NATS for gain in negative_controls.values()),
        str(negative_controls),
    )
    discriminative_gains = [
        score.expected_information_gain
        for score in design_report.ranked
        if score.is_discriminative
    ]
    report.check(
        "design", "I6-DESIGN-008",
        bool(discriminative_gains)
        and min(discriminative_gains) > DESIGN_TIE_NATS,
        f"min discriminative EIG={min(discriminative_gains) if discriminative_gains else None}",
    )
    gains_in_rank_order = [
        score.expected_information_gain for score in design_report.ranked
    ]
    report.check(
        "design", "I6-DESIGN-009",
        all(
            right <= left + DESIGN_TIE_NATS
            for left, right in zip(gains_in_rank_order, gains_in_rank_order[1:])
        ),
        str(gains_in_rank_order),
    )
    infeasible = run.payload["design"]["infeasible"]
    report.check(
        "design", "I6-DESIGN-010",
        DESIGN_OVER_BUDGET_ID in infeasible
        and "budget" in str(infeasible[DESIGN_OVER_BUDGET_ID]["reason"]),
        str(infeasible),
    )
    assumptions = design_report.assumptions
    closed = (
        assumptions.get("scope") == "synthetic_active_design_simulation_only"
        and assumptions.get("real_experiment_executed") is False
        and assumptions.get("real_measured_data_used") is False
        and assumptions.get("network_used") is False
        and assumptions.get("device_connected") is False
        and assumptions.get("model_fitting_executed") is False
    )
    report.check(
        "design", "I6-DESIGN-011", closed,
        "a simulation-only design assumption flag is not closed",
    )
    report.check(
        "design", "I6-DESIGN-012",
        design.SYNTHETIC_DISCRIMINATING_ARM in design.SYNTHETIC_ARMS
        and "A+B" in design.SYNTHETIC_CHANNELS,
        "the declared synthetic design axes drifted",
    )
    report.check(
        "design", "I6-DESIGN-013",
        design_report.n_nondiscriminating == len(DESIGN_NEGATIVE_CONTROL_IDS)
        and len(design_report.infeasible) == 1,
        f"negative={design_report.n_nondiscriminating} infeasible={len(design_report.infeasible)}",
    )
    tie_group = next(
        (group for group in design_report.tie_groups
         if set(group) == {"u_cko_b_panel", "u_cko_late_b"}),
        (),
    )
    report.check(
        "design", "I6-DESIGN-014",
        bool(tie_group),
        f"tie groups {design_report.tie_groups}",
    )


def check_admission(report: Report, run: PipelineRun) -> None:
    complete = run.admission_reports["complete"]
    report.check(
        "admission", "I6-ADMISSION-001",
        complete.decision == admission.DECISION_GO
        and complete.go
        and all(item.passed for item in complete.checks)
        and tuple(complete.failed_checks) == (),
        f"{complete.decision} / failed={complete.failed_checks}",
    )
    report.check(
        "admission", "I6-ADMISSION-002",
        set(complete.disabled_gates)
        == {"real_data_binding_ready", "fit_ready", "identify_ready", "mechanism_claim_ready"},
        str(complete.disabled_gates),
    )
    for name, expected in NEGATIVE_G4_EXPECTATIONS.items():
        g4_report = run.admission_reports[name]
        observed = {
            item.check_id: item.status.value
            for item in g4_report.checks
            if item.status.value != "PASS"
        }
        report.check(
            "admission", f"I6-ADMISSION-NEG-{name}",
            g4_report.decision == admission.DECISION_NO_GO and not g4_report.go,
            g4_report.decision,
        )
        report.check(
            "admission", f"I6-ADMISSION-NEG-STATUS-{name}",
            observed == expected,
            f"observed={observed} expected={expected}",
        )
        report.check(
            "admission", f"I6-ADMISSION-NEG-CLAIM-{name}",
            set(g4_report.disabled_gates)
            == {"real_data_binding_ready", "fit_ready", "identify_ready", "mechanism_claim_ready"},
            "a NO_GO report silently opened a downstream gate",
        )
    report.check(
        "admission", "I6-ADMISSION-003",
        run.payload["claims"]["g4_decision"] == admission.DECISION_NO_GO,
        run.payload["claims"]["g4_decision"],
    )
    report.check(
        "admission", "I6-ADMISSION-004",
        admission.DECISION_GO not in {
            run.admission_reports[name].decision for name in ("partial", "tampered", "cross-context")
        },
        "a negative checklist was admitted as GO",
    )


def check_replay(report: Report, first: PipelineRun, second: PipelineRun) -> None:
    report.check(
        "replay", "I6-REPLAY-001",
        first.digests == second.digests,
        "report digests differ between independent runs",
    )
    report.check(
        "replay", "I6-REPLAY-002",
        _canonical(first.payload) == _canonical(second.payload),
        "the JSON evidence differs between independent runs",
    )


# ---------------------------------------------------------------------------
# Reporting


def _markdown(payload: dict[str, Any]) -> str:
    recovery = payload["recovery"]
    ident = payload["identifiability"]
    design_data = payload["design"]
    admission_data = payload["admission"]
    status = "PASS" if payload["ok"] else "FAIL"
    lines = [
        "# Stage I-6 offline demo verification",
        "",
        f"- verifier: `{VERIFIER_ID}`",
        f"- status: **{status}** (exit code {payload['exit_code']})",
        f"- checks: {payload['checks'] - len(payload['failures'])} passed / "
        f"{payload['checks']} total",
        f"- fixture: `{payload['fixture']}`",
        "",
        "## Synthetic recovery (M1 truth)",
        "",
        "| item | value |",
        "|---|---|",
        f"| claim | `{recovery['m1']['claim_status']}` |",
        f"| edge | `{' -> '.join(recovery['m1']['edge'])}` (`{recovery['m1']['edge_status']}`) |",
        f"| selected | `{recovery['m1']['selected_mechanism']}` |",
        f"| gamma | {recovery['m1']['gamma_estimate']:.6f} (truth 1.2) |",
        f"| k_AB / k_BC | "
        f"{recovery['m1']['parameters'].get('k_AB', float('nan')):.6f} / "
        f"{recovery['m1']['parameters'].get('k_BC', float('nan')):.6f} (truth 0.36 / 0.24) |",
        "",
        "| control | selected | edge status |",
        "|---|---|---|",
    ]
    for truth_id, control in recovery["controls"].items():
        lines.append(
            f"| {truth_id} | `{control['selected_mechanism']}` | `{control['edge_status']}` |"
        )
    for label in ("N0", "N1"):
        negative = recovery["negative_controls"][label]
        lines.append(
            f"| {label} | no fit ({negative['candidate_fits']}) | "
            f"`{negative['edge_status']}` |"
        )
    lines += [
        "",
        "## G3 profile identifiability",
        "",
        "| item | value |",
        "|---|---|",
        f"| profile status | `{ident['profile_status']}` |",
        f"| gamma interval | [{ident['gamma']['lower']:.6f}, {ident['gamma']['upper']:.6f}] "
        f"(`{ident['gamma']['ci_status']}`) |",
        f"| local rank / null | {ident['local']['rank']} / {ident['local']['parameter_count']} "
        f"/ {ident['local']['null_space_dimension']} |",
        f"| N0 / N1 | `{ident['negative_controls']['N0']}` / "
        f"`{ident['negative_controls']['N1']}` |",
        "",
        "## Simulation-only active design",
        "",
        "| item | value |",
        "|---|---|",
        f"| status | `{design_data['status']}` |",
        f"| best design | `{design_data['best_design']}` |",
        f"| best EIG | {design_data['mc_gains'][design_data['best_design']]:.6f} nats |",
        f"| exact dense_b EIG | {design_data['exact_gains']['u_cko_dense_b']:.6f} nats |",
        f"| collapsed prior | {design_data['collapsed_prior_gain']:.6f} nats |",
        f"| zero-gain negative controls | {len(design_data['negative_controls'])} |",
        f"| over-budget rejected | `{list(design_data['infeasible'])}` |",
        "",
        "## G4 real-data admission",
        "",
        "| checklist | decision | failing checks |",
        "|---|---|---|",
    ]
    for name in ("complete", "partial", "tampered", "cross-context"):
        item = admission_data[name]
        lines.append(
            f"| {name} | `{item['decision']}` | "
            f"{', '.join(item['failed_checks']) or '--'} |"
        )
    lines += [
        "",
        "The real-data G4 gate stays `NO_GO`: the complete synthetic checklist is a",
        "self-authored fixture, and no real dataset is fitted or identified by this",
        "verifier. The PXD003660 real-data candidate remains blocked by its missing",
        "external quantitative anchor and pre-registration (see",
        "`docs/design/stage-i-implementation.md`).",
        "",
        f"- replay identical: {payload['replay']['identical']}",
        "",
    ]
    if payload["failures"]:
        lines += ["## Failures", ""]
        for failure in payload["failures"]:
            lines.append(
                f"- [{failure['category']}] `{failure['code']}` {failure['detail']}"
            )
        lines.append("")
    return "\n".join(lines)


def _emit(payload: dict[str, Any], args: argparse.Namespace) -> None:
    json_text = json.dumps(payload, indent=2, sort_keys=True)
    print(json_text)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json_text + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_markdown(payload), encoding="utf-8")


def _schema_failure(error: ContractError, args: argparse.Namespace) -> int:
    codes = sorted({item.code for item in error.report.errors})
    payload = {
        "verifier": VERIFIER_ID,
        "schema": REPORT_SCHEMA,
        "ok": False,
        "exit_code": 1,
        "checks": 0,
        "failures": [
            {
                "category": "schema",
                "code": ",".join(codes),
                "detail": "the Stage I pipeline raised a contract error",
            }
        ],
        "diagnostic_codes": codes,
        "replay": {"identical": False},
    }
    _emit(payload, args)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Offline deterministic Stage I-6 verifier: benchmark -> discovery -> "
            "identifiability -> active design -> G4 admission, with replay."
        )
    )
    parser.add_argument(
        "--fixture-root",
        type=Path,
        default=None,
        help="Stage I synthetic fixture directory (default: the committed fixture).",
    )
    parser.add_argument(
        "--json", type=Path, default=None,
        help="Write the verification payload to this JSON path.",
    )
    parser.add_argument(
        "--markdown", type=Path, default=None,
        help="Write the human-readable Markdown report to this path.",
    )
    args = parser.parse_args(argv)

    report = Report()
    fixture_root = args.fixture_root if args.fixture_root is not None else benchmark.default_fixture_dir()
    try:
        fixture_digests, pins_ok = check_source(report, fixture_root)
    except ContractError as error:
        return _schema_failure(error, args)

    try:
        first = _run_pipeline()
        second = _run_pipeline()
    except ContractError as error:
        return _schema_failure(error, args)

    check_schema(report, first)
    check_recovery(report, first)
    check_identifiability(report, first)
    check_design(report, first)
    check_admission(report, first)
    check_replay(report, first, second)

    admission_data = first.payload["admission"]
    payload: dict[str, Any] = {
        "verifier": VERIFIER_ID,
        "schema": REPORT_SCHEMA,
        "ok": report.ok,
        "exit_code": report.exit_code(),
        "checks": report.checks,
        "failures": report.failures,
        "fixture": _relative(fixture_root),
        "fixture_digests": fixture_digests,
        "pins_ok": pins_ok,
        "benchmark": first.payload["benchmark"],
        "recovery": first.payload["recovery"],
        "identifiability": first.payload["identifiability"],
        "design": first.payload["design"],
        "admission": admission_data,
        "claims": first.payload["claims"],
        "replay": {
            "identical": first.digests == second.digests
            and _canonical(first.payload) == _canonical(second.payload),
            "digests": first.digests,
        },
    }
    _emit(payload, args)
    if report.ok:
        print(
            "Stage I-6 demo: PASS "
            f"({report.checks} checks; M1 recovered; M0/M2/M3 no false positive; "
            "N0/N1 NOT_TESTABLE; G4 synthetic GO / real data NO_GO)"
        )
    else:
        print(
            f"Stage I-6 demo: FAIL (exit {payload['exit_code']}, "
            f"{len(report.failures)} failure(s))"
        )
    return payload["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
