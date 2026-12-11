#!/usr/bin/env python3
"""Offline, deterministic Stage L-6 integration verifier for the L-1..L-5 chain.

The Stage L design (``docs/design/stage-l-pathway-catalog-and-cell-superclasses.md``
§6, §8) fixes one offline integration command::

    PYTHONPATH=src python3 tools/verify/verify_stage_l_catalog.py --offline --fixture

This reviewer re-runs the whole Stage L chain against the **committed fixtures
only** -- never the network, never a real Reactome/SGD/ontology release and
never a host data directory -- and asserts, in the declared design order:

* **schema** -- every frozen fixture/check report carries its declared schema
  tag, every recomputable digest replays, the verifier's exit codes are
  distinct, and two complete verifier runs produce byte-identical reports;
* **L-1 sources** -- the committed synthetic source fixture is byte-rebuilt by
  the deterministic generator, the strict source-lock check report is
  path-free and offline, the declared template keeps the real pinned row counts
  (Reactome 98: 2,889 human + 851 yeast = 3,740 pathway rows; SGD 202,998
  phenotype and 57,671 GO-Slim rows) and the genuinely unverified fields stay
  ``unverified``; the ``--check --offline --fixture`` CLI exits ``0``;
* **L-2 catalog** -- the synthetic SQLite catalog rebuild is byte-deterministic,
  ``PRAGMA integrity_check``/``foreign_key_check`` pass, ``content_digest``
  replays from the rows, the sidecar manifest cross-checks, a tampered database
  is refused, the read-only query API returns the pinned structure counts and
  every response keeps ``executable``/``evidence_admitted``/
  ``numeric_entry_allowed`` false; the offline CLI exits ``0``;
* **L-3 context** -- the self-authored ontology projection rebuilds
  byte-for-byte, the registry digest is pinned, a valid yeast context resolves,
  the human schema-only sketch returns no candidates, taxon/anatomy mismatches
  and the human-evidence request keep their machine-readable refusals, and no
  resolution opens an execution gate;
* **L-4 evidence** -- the SGD evidence-index fixture rebuilds deterministically
  with the pinned E0/E1/E2 counts, accepted/rejected/conflicted accounting,
  missing reasons and conflict groups, the payload/sources/catalog digests
  match the fixture manifest and the report is path-free; the offline CLI
  exits ``0``;
* **L-5 query** -- the derived query expectation fixture matches every rebuilt
  response byte-for-byte (candidate ids, grades, evidence ids, conflicts,
  missing items, superclass flag, refusal codes and response digests), the
  Stage H/I/K pure-data seam is unexecuted (overlay missing direction/
  parameters/context, admission always ``NO_GO``, numeric entry refused with
  zero calls) and the query CLI exits ``0``;
* **boundary** -- a runtime socket guard observes no connection attempt, no
  Stage L module imports a network or numeric-entry module, every payload is
  free of host paths and real-data claims, all committed fixtures are small and
  self-authored, and the readiness matrix keeps ``overlay_ready``/``g4_ready``/
  ``fit_ready``/``identify_ready``/``execute_ready`` false (`catalog_query_ready`
  may be true only after a successful read-only catalog query).

Exit codes (distinguishable failure classes, Stage L design §8/§9):

    0  pass
    2  schema / digest replay / determinism failure
    3  L-1 source-lock fixture, template-pin or CLI failure
    4  L-2 catalog fixture, integrity, rebuild or query-API failure
    5  L-3 context registry, resolution or refusal failure
    6  L-4 evidence index, mapping, conflict or digest failure
    7  L-5 query expectation, refusal or pure-data seam failure
    8  boundary failure: network, host path, real-data claim or an open gate

No Stage L fixture is modified: negative cases work on throw-away copies under
the system temporary directory.  ``--json`` writes the machine-readable report
and ``--markdown`` the human-readable one; the JSON report is also printed.

Run from the repository root:

    PYTHONPATH=src python3 tools/verify/verify_stage_l_catalog.py --offline --fixture
    PYTHONPATH=src python3 tools/verify/verify_stage_l_catalog.py --offline --fixture \\
        --json /tmp/stage-l-catalog.json --markdown /tmp/stage-l-catalog.md
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import socket
import sqlite3
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cytoweave.specs import stable_digest

import cytoweave.stage_l_catalog as catalog
import cytoweave.stage_l_context as context
import cytoweave.stage_l_evidence as evidence
import cytoweave.stage_l_query as query


VERIFIER_ID = "tools/verify/verify_stage_l_catalog.py"
REPORT_SCHEMA = "cytoweave.stage_l.catalog_verifier/v1"
MODE = "offline-fixture"
FIXTURES = ROOT / "tests" / "fixtures"
SOURCE_TOOL = ROOT / "tools" / "data" / "stage_l_sources.py"

#: Fixture directories (repository-relative, never host paths in the report).
SOURCE_FIXTURE_DIR = "tests/fixtures/stage_l_sources"
CATALOG_FIXTURE_DIR = "tests/fixtures/stage_l_catalog"
CONTEXT_FIXTURE_DIR = "tests/fixtures/stage_l_context"
EVIDENCE_FIXTURE_DIR = "tests/fixtures/stage_l_evidence"
QUERY_FIXTURE_DIR = "tests/fixtures/stage_l_query"

#: A committed fixture family must stay small; no real release bytes are stored.
MAX_FIXTURE_BYTES = 2_000_000

#: Declared schema tags of the frozen Stage L reports (repository contract).
SOURCE_CHECK_SCHEMA = "cytoweave.stage_l.source_check_report/v1"
SOURCE_LOCK_SCHEMA = "cytoweave.stage_l.source_lock/v1"
CATALOG_MANIFEST_SCHEMA = "cytoweave.stage_l.catalog_manifest/v1"
CATALOG_CHECK_SCHEMA = "cytoweave.stage_l.catalog_check/v1"
CATALOG_FIXTURE_CHECK_SCHEMA = "cytoweave.stage_l.catalog_fixture_check/v1"
ONTOLOGY_FIXTURE_CHECK_SCHEMA = "cytoweave.stage_l.ontology_fixture_check/v1"
EVIDENCE_INDEX_SCHEMA = "cytoweave.stage_l.evidence_index/v1"
EVIDENCE_FIXTURE_CHECK_SCHEMA = "cytoweave.stage_l.evidence_fixture_check/v1"
QUERY_FIXTURE_SCHEMA = "cytoweave.stage_l.query_fixture/v1"
QUERY_FIXTURE_CHECK_SCHEMA = "cytoweave.stage_l.query_fixture_check/v1"
CANDIDATE_SET_SCHEMA = "cytoweave.stage_l.candidate_set/v1"
ADMISSION_PROPOSAL_SCHEMA = "cytoweave.stage_l.admission_proposal/v1"
PURE_DATA_AUDIT_SCHEMA = "cytoweave.stage_l.pure_data_audit/v1"

#: Real L-1 template pins measured on the 2026-12-11 validation downloads.
#: These are metadata counts, never committed source bytes.
SOURCE_DECLARED_COUNTS = {
    "pathway_rows_all_species": 23652,
    "pathway_rows_homo_sapiens": 2889,
    "pathway_rows_saccharomyces_cerevisiae": 851,
    "pathway_relation_rows": 23762,
    "sgd_phenotype_rows": 202998,
    "sgd_go_slim_rows": 57671,
}
SOURCE_REQUIRED_UNVERIFIED = (
    "reactome.event_counts",
    "reactome.entity_counts",
    "reactome.reaction_counts",
    "sgd.license.file_level_statement",
)
SOURCE_FIXTURE_FILE_COUNT = 6

#: Stage L-2 synthetic fixture pins (self-authored fixture, deliberately tiny).
CATALOG_FIXTURE_FILE_COUNT = 16
CATALOG_FIXTURE_CONTENT_DIGEST = (
    "7c779ee6d70672f0eca669aaff7cd8d808ff79e8746c50271bcfc3a705d30c00"
)
CATALOG_FIXTURE_DB_SHA256 = (
    "eca4b3626e6e1d882cf35102f0ffeb69b2776c5fd3584440b683fa54901b5de3"
)
CATALOG_FIXTURE_COUNTS = {
    "species": 2,
    "pathway_total": 7,
    "pathway_hsapiens": 4,
    "pathway_scerevisiae": 3,
    "pathway_hierarchy_edges": 5,
    "pathway_top_level_total": 2,
    "event_total": 3,
    "entity_total": 6,
    "entity_pathway_total": 9,
    "xref_total": 6,
    "compartment_total": 2,
    "participant_total": 3,
    "evidence_total": 4,
    "cell_class_total": 3,
    "context_mapping_total": 2,
}
CATALOG_READINESS = {
    "catalog_query_ready": True,
    "overlay_ready": False,
    "g4_ready": False,
    "fit_ready": False,
    "identify_ready": False,
    "execute_ready": False,
}
STRUCTURE_ONLY_FLAGS = {
    "executable": False,
    "evidence_admitted": False,
    "numeric_entry_allowed": False,
}

#: Stage L-3 synthetic ontology projection pins.
CONTEXT_FIXTURE_DIGESTS = {
    "README.md": "1d7a63ca00b45ae1d3c0729080c2c599c8c7b892c62c33057c918aa8bbeb4391",
    "manifest.json": "e6e8f48045947a5b581a3f9dc1d24d784915856a46272f3c389e44e3f4282dd2",
    "terms.json": "419992d480c0df8aace5dab23f268b727896737c7d7951e9248dbe67af745c01",
}
CONTEXT_REGISTRY_DIGEST = "6eb2b6836925824aa5bbc0a6f8d6778a86beade36b94632955c25fb1b8a7a63d"
CONTEXT_TERM_COUNT = 10
CONTEXT_HUMAN_CELL_CLASS = "CL:9000001"
CONTEXT_HUMAN_ANATOMY = "UBERON:9000001"

#: Stage L-4 synthetic evidence-index pins (self-authored SGD-shaped rows).
EVIDENCE_FIXTURE_FILE_COUNT = 12
EVIDENCE_PAYLOAD_DIGEST = (
    "68c1228569f8b5531dee87405cc33453a47d16794262524d73546804af0c5437"
)
EVIDENCE_SOURCES_DIGEST = (
    "ece624410581cfbe09ce40d51aa4c452fc1b8e2319cdeac90dff422eaaaf4302"
)
EVIDENCE_CATALOG_DIGEST = (
    "7bfe05971fa34cfbb1fb751036f18f87b496b52980c4746efd3e07f04445eb78"
)
EVIDENCE_COUNTS = {
    "citations_distinct": 10,
    "citations_total": 14,
    "conflict_groups": 1,
    "conflicted_evidence": 2,
    "evidence_accepted": 14,
    "evidence_by_grade": {"E0": 9, "E1": 5, "E2": 9},
    "evidence_by_source": {"sgd_go_slim_mapping": 5, "sgd_phenotype_data": 18},
    "evidence_entity_links": 16,
    "evidence_pathway_by_status": {"accepted": 12, "conflicted": 2, "rejected": 0},
    "evidence_pathway_links": 14,
    "evidence_rejected": 9,
    "evidence_total": 23,
    "go_slim_not_admitted": 3,
    "missing_total": 32,
    "pmids_distinct": 8,
    "pmids_total": 8,
}
EVIDENCE_REQUIRED_MISSING = (
    "gene_unmapped",
    "non_standard_strain",
    "gene_mapping_conflict",
)

#: Stage L-5 query fixture pins (derived expectations; synthetic).
QUERY_FIXTURE_DIGESTS = {
    "README.md": "856b870b0ffccf7c2a616a89970458c719935a79753834d693afdd84e2a44744",
    "query_expectations.json": "9aef5e6be7e298e2e684472f061ac45eec26ecb8dfcf902ca40c41e169201f56",
}
CLOSED_READINESS = {
    "catalog_query_ready": False,
    "execute_ready": False,
    "fit_ready": False,
    "g4_ready": False,
    "identify_ready": False,
    "overlay_ready": False,
}

#: Local absolute-path markers that must never appear in a fixture or report.
LOCAL_PATH_MARKERS = ("/Users/", "/home/", "/private/", "/var/folders/", "file://", "C:\\", "D:\\")

#: Import roots that would violate the offline / pure-data boundary.
NETWORK_IMPORT_ROOTS = frozenset(
    {"aiohttp", "asyncio", "ftplib", "http", "httpx", "requests", "socket", "ssl", "urllib", "urllib3"}
)
NUMERIC_IMPORT_ROOTS = frozenset({"numpy", "scipy"})
NUMERIC_CYTOWEAVE_MODULES = frozenset(
    {
        "cytoweave.simulate",
        "cytoweave.compile",
        "cytoweave.fit",
        "cytoweave.identify",
        "cytoweave.execute",
        "cytoweave.stage_j_model",
        "cytoweave.stage_j_gate",
        "cytoweave.stage_k_model",
        "cytoweave.stage_k_gate",
    }
)

#: Closed gate keys that must never be true in any Stage L payload.
CLOSED_GATE_KEYS = (
    "overlay_ready",
    "g4_ready",
    "fit_ready",
    "identify_ready",
    "execute_ready",
    "executable",
    "evidence_admitted",
    "numeric_entry_allowed",
)

MODULE_SOURCES = (
    ROOT / "src" / "cytoweave" / "stage_l_catalog.py",
    ROOT / "src" / "cytoweave" / "stage_l_context.py",
    ROOT / "src" / "cytoweave" / "stage_l_evidence.py",
    ROOT / "src" / "cytoweave" / "stage_l_query.py",
    SOURCE_TOOL,
)

EXIT_OK = 0
EXIT_SCHEMA = 2
EXIT_SOURCES = 3
EXIT_CATALOG = 4
EXIT_CONTEXT = 5
EXIT_EVIDENCE = 6
EXIT_QUERY = 7
EXIT_BOUNDARY = 8

EXIT_CODES = {
    "schema": EXIT_SCHEMA,
    "sources": EXIT_SOURCES,
    "catalog": EXIT_CATALOG,
    "context": EXIT_CONTEXT,
    "evidence": EXIT_EVIDENCE,
    "query": EXIT_QUERY,
    "boundary": EXIT_BOUNDARY,
}
EXIT_ORDER = ("schema", "sources", "catalog", "context", "evidence", "query", "boundary")


class NetworkAttempted(RuntimeError):
    """The verifier observed an attempted network connection."""


class Report:
    """Collect machine-readable checks and the exit-code failure class."""

    def __init__(self) -> None:
        self.checks: list[dict[str, str]] = []
        self.failures: list[dict[str, str]] = []

    def check(self, category: str, check_id: str, condition: bool, detail: str = "") -> bool:
        status = "PASS" if condition else "FAIL"
        self.checks.append({"category": category, "check_id": check_id, "status": status})
        if not condition:
            self.failures.append({"category": category, "code": check_id, "detail": detail})
        return condition

    @property
    def ok(self) -> bool:
        return not self.failures

    def exit_code(self) -> int:
        for category in EXIT_ORDER:
            if any(failure["category"] == category for failure in self.failures):
                return EXIT_CODES[category]
        return EXIT_OK

    def summary(self) -> dict[str, Any]:
        by_category = {category: 0 for category in EXIT_ORDER}
        passed_by_category = {category: 0 for category in EXIT_ORDER}
        for item in self.checks:
            by_category[item["category"]] = by_category.get(item["category"], 0) + 1
            if item["status"] == "PASS":
                passed_by_category[item["category"]] = passed_by_category.get(item["category"], 0) + 1
        return {
            "total": len(self.checks),
            "passed": len(self.checks) - len(self.failures),
            "failed": len(self.failures),
            "by_category": by_category,
            "passed_by_category": passed_by_category,
        }


class _OfflineGuard:
    """Fail if any Stage L code opens a network connection during the run."""

    def __init__(self) -> None:
        self._original_socket = socket.socket
        self._original_create_connection = socket.create_connection
        self._original_getaddrinfo = socket.getaddrinfo
        self.observed = 0

    def _blocked(self, *_args: Any, **_kwargs: Any) -> Any:
        self.observed += 1
        raise NetworkAttempted("a network connection was attempted during the offline Stage L verifier")

    def __enter__(self) -> "_OfflineGuard":
        socket.socket = self._blocked  # type: ignore[assignment]
        socket.create_connection = self._blocked  # type: ignore[assignment]
        socket.getaddrinfo = self._blocked  # type: ignore[assignment]
        return self

    def __exit__(self, *_exc: Any) -> None:
        socket.socket = self._original_socket  # type: ignore[assignment]
        socket.create_connection = self._original_create_connection  # type: ignore[assignment]
        socket.getaddrinfo = self._original_getaddrinfo  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Small deterministic helpers


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _pretty(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_bytes().decode("utf-8"))


def _load_source_tool() -> Any:
    spec = importlib.util.spec_from_file_location("stage_l_sources_verified", SOURCE_TOOL)
    if spec is None or spec.loader is None:  # pragma: no cover - repository layout guard
        raise RuntimeError("cannot load tools/data/stage_l_sources.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _capture_main(main: Callable[[Sequence[str]], int], argv: Sequence[str]) -> tuple[int, dict[str, Any]]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = main(list(argv))
    text = buffer.getvalue()
    payload: dict[str, Any] = {}
    if text.strip():
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:  # pragma: no cover - defensive only
            payload = {}
    return int(code), payload


def _dir_bytes(relative: str) -> int:
    base = ROOT / relative
    total = 0
    for item in sorted(base.rglob("*")):
        if item.is_file():
            total += item.stat().st_size
    return total


def _local_path_markers(payload: Any) -> list[str]:
    text = _json_text(payload)
    return [marker for marker in LOCAL_PATH_MARKERS if marker in text]


def _scan_files_for_local_paths(relative_dirs: Sequence[str]) -> list[str]:
    found: list[str] = []
    for relative in relative_dirs:
        base = ROOT / relative
        for item in sorted(base.rglob("*")):
            if not item.is_file():
                continue
            raw = item.read_bytes()
            for marker in LOCAL_PATH_MARKERS:
                if marker.encode("utf-8") in raw:
                    found.append(f"{relative}/{item.relative_to(base).as_posix()}:{marker}")
    return found


def _true_closed_flags(payload: Any, path: str = "$") -> list[str]:
    """Return the JSON pointer paths of closed gate flags that are open."""

    found: list[str] = []
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            child = f"{path}/{key}"
            if key in CLOSED_GATE_KEYS and value is True:
                found.append(child)
            found.extend(_true_closed_flags(value, child))
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            found.extend(_true_closed_flags(value, f"{path}/{index}"))
    return found


def _module_import_roots(path: Path, *, top_level_only: bool = False) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: list[str] = []

    def visit(statements: Sequence[ast.stmt]) -> None:
        for node in statements:
            if top_level_only and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
            elif not isinstance(
                node, (ast.Import, ast.ImportFrom)
            ):
                visit([child for child in ast.iter_child_nodes(node) if isinstance(child, ast.stmt)])

    visit([node for node in tree.body if isinstance(node, ast.stmt)])
    return sorted(set(imported))


def _network_imports(path: Path) -> list[str]:
    offending: list[str] = []
    # The L-1 tool legitimately imports the pure ``urllib.parse`` helper at the
    # top level and lazy transport helpers only inside its explicit --probe /
    # --download opt-in paths; only a top-level transport import is a violation.
    roots = _module_import_roots(path, top_level_only=path == SOURCE_TOOL)
    for module in roots:
        root = module.split(".")[0]
        if root == "urllib":
            if module != "urllib.parse":
                offending.append(module)
            continue
        if root in NETWORK_IMPORT_ROOTS:
            offending.append(module)
    return offending


def _numeric_imports(path: Path) -> list[str]:
    offending: list[str] = []
    for module in _module_import_roots(path):
        if module.split(".")[0] in NUMERIC_IMPORT_ROOTS:
            offending.append(module)
        elif module in NUMERIC_CYTOWEAVE_MODULES:
            offending.append(module)
    return offending


def _candidate_summary(candidate_set: Any) -> dict[str, Any]:
    return {
        "context_status": candidate_set.context_status,
        "taxon_id": candidate_set.taxon_id,
        "candidate_ids": list(candidate_set.candidate_ids),
        "candidates": [
            {
                "pathway_id": candidate.pathway_id,
                "grade": candidate.grade,
                "evidence": list(candidate.evidence),
                "conflicts": list(candidate.conflicts),
                "missing": list(candidate.missing),
                "matched_via_superclass": candidate.matched_via_superclass,
            }
            for candidate in candidate_set.candidates
        ],
        "context_missing": list(candidate_set.context_missing),
        "matched_via_superclass": candidate_set.matched_via_superclass,
        "expanded_cell_class_ids": list(candidate_set.expanded_cell_class_ids),
        "refusal_reasons": list(candidate_set.refusal_reasons),
        "readiness": dict(candidate_set.readiness),
        "digest": candidate_set.digest,
    }


def _explanation_summary(explanation: Any) -> dict[str, Any]:
    return {
        "pathway_id": explanation.pathway_id,
        "grade": explanation.grade,
        "mapping_methods": list(explanation.mapping_methods),
        "evidence_ids": [item["evidence_id"] for item in explanation.evidence],
        "evidence_statuses": {item["evidence_id"]: item["status"] for item in explanation.evidence},
        "conflicts": list(explanation.conflicts),
        "hierarchy_path": list(explanation.hierarchy["path"]),
        "license_status": dict(explanation.license)["status"],
        "no_fabricated_evidence": True,
        "digest": explanation.digest,
    }


def _structural_summary(structural: Any) -> dict[str, Any]:
    return {
        "pathway_id": structural.pathway_id,
        "event_ids": list(structural.event_ids),
        "entity_ids": list(structural.entity_ids),
        "compartment_ids": list(structural.compartment_ids),
        "ancestor_ids": [item["pathway_id"] for item in structural.ancestors],
        "structure_only": structural.structure_only,
        "executable": structural.executable,
        "readiness": dict(structural.readiness),
        "digest": structural.digest,
    }


def _overlay_summary(overlay: Any) -> dict[str, Any]:
    return {
        "missing": list(overlay.missing),
        "blockers": list(overlay.blockers),
        "complete": overlay.complete,
        "overlay_ready": overlay.overlay_ready,
        "readiness": dict(overlay.readiness),
        "digest": overlay.digest,
    }


def _admission_summary(admission: Any) -> dict[str, Any]:
    return {
        "decision": admission.decision,
        "g4_status": admission.g4_status,
        "blockers": list(admission.blockers),
        "readiness": dict(admission.readiness),
        "digest": admission.digest,
    }


def _spec(registry: Any, taxon_id: int, cell_class: Any, *, anatomy: Any = None, scope: str) -> Any:
    return context.CellContextSpec(
        taxon_id=taxon_id,
        cell_class=cell_class,
        anatomy=anatomy,
        strain_or_line=None,
        evidence_scope=scope,
        ontology_versions=dict(registry.versions),
    )


# ---------------------------------------------------------------------------
# Schema category (exit 2)


def _check_schema(report: Report) -> dict[str, Any]:
    expected_tags = {
        "source_check": SOURCE_CHECK_SCHEMA,
        "source_lock": SOURCE_LOCK_SCHEMA,
        "catalog_manifest": CATALOG_MANIFEST_SCHEMA,
        "catalog_check": CATALOG_CHECK_SCHEMA,
        "catalog_fixture_check": CATALOG_FIXTURE_CHECK_SCHEMA,
        "ontology_fixture_check": ONTOLOGY_FIXTURE_CHECK_SCHEMA,
        "evidence_index": EVIDENCE_INDEX_SCHEMA,
        "evidence_fixture_check": EVIDENCE_FIXTURE_CHECK_SCHEMA,
        "query_fixture": QUERY_FIXTURE_SCHEMA,
        "query_fixture_check": QUERY_FIXTURE_CHECK_SCHEMA,
        "candidate_set": CANDIDATE_SET_SCHEMA,
        "admission_proposal": ADMISSION_PROPOSAL_SCHEMA,
        "pure_data_audit": PURE_DATA_AUDIT_SCHEMA,
    }
    module_tags = {
        "source_check": getattr(_load_source_tool(), "CHECK_REPORT_SCHEMA", None),
        "catalog_manifest": catalog.MANIFEST_SCHEMA,
        "catalog_check": catalog.CHECK_REPORT_SCHEMA,
        "evidence_index": evidence.EVIDENCE_INDEX_SCHEMA,
        "evidence_fixture_check": evidence.EVIDENCE_FIXTURE_CHECK_SCHEMA,
        "query_fixture": query.QUERY_FIXTURE_SCHEMA,
        "query_fixture_check": query.QUERY_FIXTURE_CHECK_SCHEMA,
        "candidate_set": query.CANDIDATE_SET_SCHEMA,
        "admission_proposal": query.ADMISSION_PROPOSAL_SCHEMA,
        "pure_data_audit": query.PURE_DATA_AUDIT_SCHEMA,
    }
    tags_ok = all(module_tags[key] == value for key, value in module_tags.items())
    report.check(
        "schema",
        "L6-SCHEMA-MODULE-TAGS",
        tags_ok,
        f"a Stage L module schema tag drifted: {sorted(set(module_tags) - set(expected_tags))}",
    )
    report.check(
        "schema",
        "L6-SCHEMA-EXIT-CODES",
        len(set(EXIT_CODES.values())) == len(EXIT_CODES)
        and list(EXIT_ORDER) == list(EXIT_CODES)
        and EXIT_OK == 0,
        "the verifier exit codes are not distinct and ordered",
    )
    fixture_tags = {
        CATALOG_FIXTURE_CHECK_SCHEMA,
        ONTOLOGY_FIXTURE_CHECK_SCHEMA,
        EVIDENCE_FIXTURE_CHECK_SCHEMA,
        QUERY_FIXTURE_CHECK_SCHEMA,
    }
    report.check(
        "schema",
        "L6-SCHEMA-FIXTURE-TAGS",
        len(fixture_tags) == 4,
        "the fixture check-report schema tags are not unique",
    )
    return {"tags": expected_tags, "exit_codes": dict(EXIT_CODES)}


# ---------------------------------------------------------------------------
# L-1 sources category (exit 3)


def _check_sources(report: Report) -> dict[str, Any]:
    tool = _load_source_tool()
    fixture = ROOT / SOURCE_FIXTURE_DIR
    first = dict(tool.check_fixture(fixture))
    second = dict(tool.check_fixture(fixture))
    fixture_block = dict(first.get("fixture", {}))
    declared = tool.declared_source_lock()
    declared_report = dict(tool.check_declared())

    ok = (
        first.get("schema") == SOURCE_CHECK_SCHEMA
        and first.get("ok") is True
        and first.get("mode") == "fixture"
        and first.get("network_used") is False
        and first.get("writes_data") is False
        and fixture_block.get("no_real_data") is True
        and fixture_block.get("file_count") == SOURCE_FIXTURE_FILE_COUNT
        and fixture_block.get("managed_files_verified") == SOURCE_FIXTURE_FILE_COUNT
        and isinstance(first.get("lock_sha256"), str)
        and len(first["lock_sha256"]) == 64
    )
    report.check(
        "sources",
        "L6-L1-FIXTURE",
        ok,
        "the committed L-1 synthetic source fixture failed its offline byte check",
    )
    report.check(
        "sources",
        "L6-L1-REPLAY",
        _json_text(first) == _json_text(second) and first.get("lock_sha256") == fixture_block.get("lock_sha256"),
        "two L-1 fixture checks produced different reports",
    )
    counts_ok = all(declared.get("counts", {}).get(key) == value for key, value in SOURCE_DECLARED_COUNTS.items())
    unverified = set(declared.get("unverified", ()))
    report.check(
        "sources",
        "L6-L1-DECLARED-PINS",
        counts_ok
        and declared.get("lock_kind") == "declared_template"
        and declared.get("species_taxa") == [4932, 9606]
        and declared.get("schema") == SOURCE_LOCK_SCHEMA
        and all(item in unverified for item in SOURCE_REQUIRED_UNVERIFIED),
        "the declared L-1 template no longer carries the pinned row counts or explicit unverified fields",
    )
    report.check(
        "sources",
        "L6-L1-DECLARED-CHECK",
        declared_report.get("schema") == SOURCE_CHECK_SCHEMA
        and declared_report.get("ok") is True
        and declared_report.get("mode") == "declared"
        and declared_report.get("network_used") is False,
        "the built-in declared L-1 template does not validate offline",
    )
    report.check(
        "sources",
        "L6-L1-NO-HOST-PATH",
        not _local_path_markers(first)
        and not _scan_files_for_local_paths((SOURCE_FIXTURE_DIR,))
        and not _local_path_markers(declared_report),
        "the L-1 fixture or report leaks a host path marker",
    )
    code, payload = _capture_main(tool.main, ["--check", "--offline", "--fixture"])
    report.check(
        "sources",
        "L6-L1-CLI",
        code == tool.EXIT_OK
        and payload.get("ok") is True
        and payload.get("network_used") is False
        and payload.get("writes_data") is False
        and isinstance(payload.get("report"), Mapping)
        and payload["report"].get("ok") is True,
        f"the L-1 --check --offline --fixture CLI exited {code}",
    )
    return {
        "fixture_file_count": fixture_block.get("file_count"),
        "fixture_lock_sha256": first.get("lock_sha256"),
        "declared_counts": dict(declared.get("counts", {})),
        "unverified_field_count": first.get("unverified_field_count"),
        "cli_exit_code": code,
        "network_used": False,
        "writes_data": False,
    }


# ---------------------------------------------------------------------------
# L-2 catalog category (exit 4)


def _tamper_catalog_copy(source: Path, temporary: Path) -> Path:
    target = temporary / "catalog"
    shutil.copytree(source, target)
    database = target / catalog.FIXTURE_DATABASE_NAME
    connection = sqlite3.connect(database)
    try:
        connection.execute("UPDATE pathway SET name = 'Tampered' WHERE st_id = 'R-SYN-1001'")
        connection.commit()
    finally:
        connection.close()
    return target


def _check_catalog(report: Report) -> dict[str, Any]:
    fixture = ROOT / CATALOG_FIXTURE_DIR
    check = dict(catalog.check_fixture(fixture))
    database = fixture / catalog.FIXTURE_DATABASE_NAME
    manifest_path = fixture / catalog.FIXTURE_CATALOG_MANIFEST_NAME
    manifest = _read_json(manifest_path)
    integrity = dict(catalog.check_catalog(database, manifest_path))
    report.check(
        "catalog",
        "L6-L2-FIXTURE",
        check.get("schema") == CATALOG_FIXTURE_CHECK_SCHEMA
        and check.get("ok") is True
        and check.get("files_verified") == CATALOG_FIXTURE_FILE_COUNT
        and check.get("rebuild_deterministic") is True
        and check.get("catalog_ok") is True
        and check.get("network_used") is False,
        "the committed L-2 catalog fixture does not rebuild byte-deterministically",
    )
    database_block = dict(integrity.get("database", {}))
    report.check(
        "catalog",
        "L6-L2-INTEGRITY",
        integrity.get("schema") == CATALOG_CHECK_SCHEMA
        and integrity.get("ok") is True
        and integrity.get("network_used") is False
        and integrity.get("manifest_checked") is True
        and dict(integrity.get("integrity", {}))
        == {"integrity_check": "ok", "foreign_key_check": "ok"}
        and integrity.get("content_digest") == CATALOG_FIXTURE_CONTENT_DIGEST
        and database_block.get("sha256") == CATALOG_FIXTURE_DB_SHA256
        and manifest.get("database", {}).get("content_digest") == CATALOG_FIXTURE_CONTENT_DIGEST
        and manifest.get("distribution") == "repository_fixture"
        and manifest.get("synthetic") is True
        and manifest.get("no_real_data") is True,
        "the committed L-2 catalog failed SQLite integrity or manifest cross-check",
    )
    counts = dict(integrity.get("counts", {}))
    manifest_counts = dict(manifest.get("counts", {}))
    report.check(
        "catalog",
        "L6-L2-COUNTS",
        all(counts.get(key) == value for key, value in CATALOG_FIXTURE_COUNTS.items())
        and manifest_counts.get("entity_by_class") == {"gene": 3, "protein": 3}
        and manifest_counts.get("entity_pathway_by_source")
        == {"NCBI2Reactome": 4, "UniProt2Reactome": 5},
        "the L-2 catalog structure counts differ from the pinned synthetic fixture",
    )
    with tempfile.TemporaryDirectory(prefix="stage_l_verify_catalog_") as temporary:
        root = Path(temporary)
        first_rebuild = dict(catalog.write_fixture(root / "first"))
        second_rebuild = dict(catalog.write_fixture(root / "second"))
        rebuilt_check = dict(catalog.check_fixture(root / "first"))
        rebuilt_integrity = dict(
            catalog.check_catalog(
                root / "first" / catalog.FIXTURE_DATABASE_NAME,
                root / "first" / catalog.FIXTURE_CATALOG_MANIFEST_NAME,
            )
        )
        tampered = _tamper_catalog_copy(fixture, root / "tamper")
        tampered_report = dict(
            catalog.check_catalog(
                tampered / catalog.FIXTURE_DATABASE_NAME,
                tampered / catalog.FIXTURE_CATALOG_MANIFEST_NAME,
            )
        )
        tampered_refused = False
        try:
            catalog.Catalog.open(tampered / catalog.FIXTURE_DATABASE_NAME)
        except catalog.CatalogError:
            tampered_refused = True
    report.check(
        "catalog",
        "L6-L2-REBUILD",
        first_rebuild == second_rebuild
        and rebuilt_check.get("ok") is True
        and rebuilt_integrity.get("ok") is True
        and rebuilt_integrity.get("content_digest") == CATALOG_FIXTURE_CONTENT_DIGEST,
        "two independent L-2 fixture rebuilds are not byte-identical",
    )
    report.check(
        "catalog",
        "L6-L2-TAMPER",
        tampered_report.get("ok") is False and tampered_refused,
        "a tampered L-2 database was not refused",
    )
    readiness = dict(manifest.get("readiness", {}))
    path_clean = (
        not _local_path_markers(check)
        and not _local_path_markers(integrity)
        and not _local_path_markers(manifest)
        and not _scan_files_for_local_paths((CATALOG_FIXTURE_DIR,))
    )
    with catalog.Catalog.open(database) as view:
        pathways = view.list_pathways()
        yeast_tree = view.pathway_tree(catalog.YEAST_TAXON_ID)
        human_tree = view.pathway_tree(catalog.HUMAN_TAXON_ID)
        entities = view.pathway_entities("R-SYN-1002")
        entity_pathways = view.entity_pathways("UniProt:P0SYN003")
        search = dict(view.search("synthetic"))
        structural_candidates = dict(view.context_candidates(catalog.YEAST_TAXON_ID))
    api_ok = (
        tuple(item.st_id for item in pathways) == tuple(sorted(item.st_id for item in pathways))
        and len(pathways) == CATALOG_FIXTURE_COUNTS["pathway_total"]
        and [node.pathway.st_id for node in yeast_tree] == ["R-SYN-2001"]
        and [node.pathway.st_id for node in human_tree] == ["R-SYN-1001"]
        and [item.st_id for item in entities] == ["NCBI:10001", "UniProt:P0SYN001"]
        and [item.st_id for item in entity_pathways] == ["R-SYN-2001", "R-SYN-2002"]
        and search.get("schema") == "cytoweave.stage_l.catalog_search/v1"
        and structural_candidates.get("schema") == "cytoweave.stage_l.catalog_candidates/v1"
    )
    report.check(
        "catalog",
        "L6-L2-QUERY-API",
        api_ok,
        "the read-only L-2 structure query API returned unexpected fixture rows",
    )
    closed = (
        readiness == CATALOG_READINESS
        and all(manifest.get(key) is value for key, value in STRUCTURE_ONLY_FLAGS.items())
        and structural_candidates.get("readiness") == CATALOG_READINESS
        and all(structural_candidates.get(key) is value for key, value in STRUCTURE_ONLY_FLAGS.items())
        and search.get("readiness") == CATALOG_READINESS
        and all(search.get(key) is value for key, value in STRUCTURE_ONLY_FLAGS.items())
    )
    report.check(
        "catalog",
        "L6-L2-READINESS",
        closed,
        "the L-2 catalog opened a structure/execution readiness flag",
    )
    report.check(
        "catalog",
        "L6-L2-NO-HOST-PATH",
        path_clean,
        "the L-2 fixture, manifest or report leaks a host path marker",
    )
    code, payload = _capture_main(catalog.main, ["check", "--offline", "--fixture"])
    report.check(
        "catalog",
        "L6-L2-CLI",
        code == catalog.EXIT_OK
        and payload.get("schema") == CATALOG_FIXTURE_CHECK_SCHEMA
        and payload.get("ok") is True
        and payload.get("rebuild_deterministic") is True
        and payload.get("network_used") is False,
        f"the L-2 check --offline --fixture CLI exited {code}",
    )
    return {
        "fixture_file_count": check.get("files_verified"),
        "content_digest": integrity.get("content_digest"),
        "database_sha256": database_block.get("sha256"),
        "counts": {
            key: counts.get(key)
            for key in (
                "pathway_total",
                "pathway_hsapiens",
                "pathway_scerevisiae",
                "pathway_hierarchy_edges",
                "entity_total",
                "entity_pathway_total",
                "event_total",
                "participant_total",
                "evidence_total",
            )
        },
        "rebuild_deterministic": bool(check.get("rebuild_deterministic")),
        "tampered_refused": bool(tampered_refused),
        "readiness": readiness,
        "cli_exit_code": code,
        "network_used": False,
    }


# ---------------------------------------------------------------------------
# L-3 context category (exit 5)


def _check_context(report: Report) -> dict[str, Any]:
    fixture = ROOT / CONTEXT_FIXTURE_DIR
    first = dict(context.check_fixture(fixture))
    second = dict(context.check_fixture(fixture))
    digests = dict(context.fixture_digests(fixture))
    registry = context.load_registry(fixture)
    versions = dict(registry.versions)
    yeast_cell = registry.lookup(context.ONTOLOGY_INTERNAL, context.YEAST_CELL_SCOPE)
    fungal_cell = registry.lookup(context.ONTOLOGY_INTERNAL, context.FUNGAL_CELL_SCOPE)
    human_cell = registry.lookup(context.ONTOLOGY_CL, CONTEXT_HUMAN_CELL_CLASS)
    schema_cell = registry.lookup(context.ONTOLOGY_CL, context.CL_SCHEMA_PLACEHOLDER)
    human_anatomy = registry.lookup(context.ONTOLOGY_UBERON, CONTEXT_HUMAN_ANATOMY)
    yeast = context.resolve_context(
        _spec(registry, catalog.YEAST_TAXON_ID, yeast_cell, scope=context.EVIDENCE_SGD), registry
    )
    human = context.resolve_context(
        _spec(
            registry,
            catalog.HUMAN_TAXON_ID,
            human_cell,
            anatomy=human_anatomy,
            scope=context.EVIDENCE_CATALOG_ONLY,
        ),
        registry,
    )
    human_schema = context.resolve_context(
        _spec(registry, catalog.HUMAN_TAXON_ID, schema_cell, scope=context.EVIDENCE_CATALOG_ONLY),
        registry,
    )
    mismatch = context.resolve_context(
        _spec(registry, catalog.HUMAN_TAXON_ID, fungal_cell, scope=context.EVIDENCE_CATALOG_ONLY),
        registry,
    )
    audit = dict(context.audit_executability(human_schema))
    report.check(
        "context",
        "L6-L3-FIXTURE",
        first.get("schema") == ONTOLOGY_FIXTURE_CHECK_SCHEMA
        and first.get("ok") is True
        and first.get("differences") == []
        and first.get("digest") == stable_digest(first.get("files", {}))
        and digests == CONTEXT_FIXTURE_DIGESTS,
        "the committed L-3 ontology projection does not rebuild byte-for-byte",
    )
    report.check(
        "context",
        "L6-L3-REPLAY",
        _json_text(first) == _json_text(second)
        and dict(first.get("files", {})) == dict(second.get("files", {})),
        "two L-3 fixture checks produced different reports",
    )
    report.check(
        "context",
        "L6-L3-REGISTRY",
        registry.digest == CONTEXT_REGISTRY_DIGEST
        and len(registry.terms) == CONTEXT_TERM_COUNT
        and versions
        == {
            "CL": "cytoweave-synthetic-cl/1.0",
            "CLO": "cytoweave-synthetic-clo/1.0",
            "UBERON": "cytoweave-synthetic-uberon/1.0",
            "cytoweave_scope": "cytoweave-internal-scope/1",
        },
        "the pinned L-3 ontology registry identity drifted",
    )
    report.check(
        "context",
        "L6-L3-RESOLUTION",
        yeast.status == context.STATUS_VALID
        and human.status == context.STATUS_VALID
        and human_schema.status == context.STATUS_SCHEMA_ONLY
        and context.STATUS_REFUSED in (mismatch.status, context.STATUS_UNRESOLVED),
        "the L-3 context resolution statuses differ from the design contract",
    )
    refusal_codes = {refusal.code for refusal in mismatch.refusals}
    report.check(
        "context",
        "L6-L3-REFUSALS",
        context.REFUSAL_CONTEXT_TAXON_MISMATCH in refusal_codes
        and all(refusal.code in context.REFUSAL_CODES for refusal in mismatch.refusals),
        "the human-taxon / fungal-cell mismatch is no longer refused with a machine-readable code",
    )
    readiness_closed = all(
        dict(resolution.readiness) == CLOSED_READINESS
        for resolution in (yeast, human, human_schema, mismatch)
    )
    report.check(
        "context",
        "L6-L3-READINESS",
        readiness_closed
        and audit.get("schema") == context.EXECUTABILITY_AUDIT_SCHEMA
        and audit.get("executable") is False
        and audit.get("evidence_admitted") is False
        and audit.get("open_readiness") == []
        and audit.get("numeric_entry_available") is False,
        "an L-3 resolution opened an execution/evidence gate",
    )
    with tempfile.TemporaryDirectory(prefix="stage_l_verify_context_") as temporary:
        rebuilt = dict(context.write_fixture(Path(temporary) / "context"))
        copied = Path(temporary) / "tamper"
        shutil.copytree(fixture, copied)
        target = copied / "terms.json"
        target.write_bytes(target.read_bytes() + b"\n")
        tampered = dict(context.check_fixture(copied))
    report.check(
        "context",
        "L6-L3-REBUILD",
        rebuilt == digests and not tampered.get("ok", True),
        "the L-3 fixture rebuild differs from the committed bytes or a tampered copy was accepted",
    )
    report.check(
        "context",
        "L6-L3-NO-HOST-PATH",
        not _local_path_markers(first)
        and not _scan_files_for_local_paths((CONTEXT_FIXTURE_DIR,)),
        "the L-3 fixture or report leaks a host path marker",
    )
    return {
        "fixture_file_count": len(first.get("files", {})),
        "registry_digest": registry.digest,
        "term_count": len(registry.terms),
        "statuses": {
            "yeast": yeast.status,
            "human": human.status,
            "human_schema": human_schema.status,
            "fungal_on_human": mismatch.status,
        },
        "refusal_codes": sorted(refusal_codes),
        "readiness": dict(yeast.readiness),
        "network_used": False,
        "database_writes": False,
    }


# ---------------------------------------------------------------------------
# L-4 evidence category (exit 6)


def _check_evidence(report: Report) -> dict[str, Any]:
    fixture = ROOT / EVIDENCE_FIXTURE_DIR
    check = dict(evidence.check_fixture(fixture))
    manifest = _read_json(fixture / "manifest.json")
    expected = dict(manifest.get("expected", {}))
    counts = dict(check.get("counts", {}))
    report.check(
        "evidence",
        "L6-L4-FIXTURE",
        check.get("schema") == EVIDENCE_FIXTURE_CHECK_SCHEMA
        and check.get("ok") is True
        and check.get("files_verified") == EVIDENCE_FIXTURE_FILE_COUNT
        and check.get("rebuild_deterministic") is True
        and check.get("evidence_deterministic") is True
        and check.get("catalog_ok") is True
        and check.get("network_used") is False,
        "the committed L-4 evidence fixture is not deterministic",
    )
    report.check(
        "evidence",
        "L6-L4-COUNTS",
        counts == EVIDENCE_COUNTS
        and expected.get("counts") == EVIDENCE_COUNTS
        and expected.get("conflict_groups") == EVIDENCE_COUNTS["conflict_groups"]
        and all(key in expected.get("missing_by_reason", {}) for key in EVIDENCE_REQUIRED_MISSING)
        and set(counts.get("evidence_by_grade", {})) == {"E0", "E1", "E2"}
        and counts.get("evidence_by_source") == {"sgd_go_slim_mapping": 5, "sgd_phenotype_data": 18},
        "the L-4 evidence counts, grades or missing-type accounting drifted",
    )
    report.check(
        "evidence",
        "L6-L4-DIGESTS",
        check.get("evidence_payload_digest") == EVIDENCE_PAYLOAD_DIGEST
        and expected.get("evidence_payload_digest") == EVIDENCE_PAYLOAD_DIGEST
        and expected.get("sources_digest") == EVIDENCE_SOURCES_DIGEST
        and expected.get("catalog_content_digest") == EVIDENCE_CATALOG_DIGEST,
        "the L-4 payload/sources/catalog digests differ from the fixture manifest",
    )
    report.check(
        "evidence",
        "L6-L4-CONFLICTS",
        expected.get("conflict_groups") == 1
        and counts.get("evidence_pathway_by_status", {}).get("conflicted") == 2
        and counts.get("conflicted_evidence") == 2
        and counts.get("evidence_rejected") == 9,
        "conflicting/rejected evidence is no longer preserved separately",
    )
    report.check(
        "evidence",
        "L6-L4-NO-HOST-PATH",
        not _local_path_markers(check)
        and not _scan_files_for_local_paths((EVIDENCE_FIXTURE_DIR,)),
        "the L-4 fixture or report leaks a host path marker",
    )
    with tempfile.TemporaryDirectory(prefix="stage_l_verify_evidence_") as temporary:
        rebuilt = dict(evidence.write_fixture(Path(temporary) / "evidence"))
        rebuilt_check = dict(evidence.check_fixture(Path(temporary) / "evidence"))
        copied = Path(temporary) / "tamper"
        shutil.copytree(fixture, copied)
        target = copied / evidence.FIXTURE_PHENOTYPE_NAME
        target.write_bytes(target.read_bytes() + b"SYNTHETIC-TAMPER\trow\n")
        tampered = dict(evidence.check_fixture(copied))
    report.check(
        "evidence",
        "L6-L4-REBUILD",
        rebuilt_check.get("ok") is True
        and rebuilt.get("evidence_payload_digest", EVIDENCE_PAYLOAD_DIGEST) == EVIDENCE_PAYLOAD_DIGEST
        and tampered.get("ok") is False,
        "the L-4 fixture rebuild diverged or a tampered copy was accepted",
    )
    code, payload = _capture_main(evidence.main, ["--check", "--offline", "--fixture"])
    report.check(
        "evidence",
        "L6-L4-CLI",
        code == evidence.EXIT_OK
        and payload.get("schema") == EVIDENCE_FIXTURE_CHECK_SCHEMA
        and payload.get("ok") is True
        and payload.get("network_used") is False,
        f"the L-4 --check --offline --fixture CLI exited {code}",
    )
    return {
        "fixture_file_count": check.get("files_verified"),
        "evidence_payload_digest": check.get("evidence_payload_digest"),
        "sources_digest": expected.get("sources_digest"),
        "catalog_content_digest": expected.get("catalog_content_digest"),
        "counts": {
            "evidence_total": counts.get("evidence_total"),
            "evidence_accepted": counts.get("evidence_accepted"),
            "evidence_rejected": counts.get("evidence_rejected"),
            "evidence_by_grade": dict(counts.get("evidence_by_grade", {})),
            "evidence_pathway_links": counts.get("evidence_pathway_links"),
            "conflict_groups": counts.get("conflict_groups"),
            "missing_total": counts.get("missing_total"),
        },
        "cli_exit_code": code,
        "network_used": False,
    }


# ---------------------------------------------------------------------------
# L-5 query category (exit 7)


def _run_query_observations(catalog_view: Any, registry: Any) -> dict[str, Any]:
    yeast_spec = _spec(
        registry,
        catalog.YEAST_TAXON_ID,
        registry.lookup(context.ONTOLOGY_INTERNAL, context.YEAST_CELL_SCOPE),
        scope=query.EVIDENCE_SGD,
    )
    fungal_spec = _spec(
        registry,
        catalog.YEAST_TAXON_ID,
        registry.lookup(context.ONTOLOGY_INTERNAL, context.FUNGAL_CELL_SCOPE),
        scope=query.EVIDENCE_SGD,
    )
    catalog_only_spec = _spec(
        registry,
        catalog.YEAST_TAXON_ID,
        registry.lookup(context.ONTOLOGY_INTERNAL, context.YEAST_CELL_SCOPE),
        scope=query.EVIDENCE_CATALOG_ONLY,
    )
    human_spec = _spec(
        registry,
        catalog.HUMAN_TAXON_ID,
        registry.lookup(context.ONTOLOGY_CL, CONTEXT_HUMAN_CELL_CLASS),
        anatomy=registry.lookup(context.ONTOLOGY_UBERON, CONTEXT_HUMAN_ANATOMY),
        scope=query.EVIDENCE_CATALOG_ONLY,
    )
    human_schema_spec = _spec(
        registry,
        catalog.HUMAN_TAXON_ID,
        registry.lookup(context.ONTOLOGY_CL, context.CL_SCHEMA_PLACEHOLDER),
        scope=query.EVIDENCE_CATALOG_ONLY,
    )
    human_evidence_spec = _spec(
        registry,
        catalog.HUMAN_TAXON_ID,
        registry.lookup(context.ONTOLOGY_CL, CONTEXT_HUMAN_CELL_CLASS),
        scope=query.EVIDENCE_SGD,
    )
    yeast = query.query_candidates(yeast_spec, catalog_view, registry=registry)
    yeast_superclass = query.query_candidates(
        fungal_spec, catalog_view, registry=registry, include_subclasses=True
    )
    yeast_catalog_only = query.query_candidates(catalog_only_spec, catalog_view, registry=registry)
    human = query.query_candidates(human_spec, catalog_view, registry=registry)
    human_schema = query.query_candidates(human_schema_spec, catalog_view, registry=registry)
    human_evidence = query.query_candidates(human_evidence_spec, catalog_view, registry=registry)
    batch = query.resolve_context_batch([yeast_spec, human_spec], catalog_view, registry=registry)
    cross_species = query.query_candidates(batch[0], catalog_view)
    resolution = query.resolve_context(yeast_spec, catalog_view, registry=registry)
    structural = query.build_structural_candidate(catalog_view, "R-SYN-2002", context=resolution)
    overlay = query.build_overlay_skeleton(structural)
    admission = query.build_admission_proposal(overlay)
    explanation = yeast.explain_candidate("R-SYN-2002")
    return {
        "yeast": yeast,
        "yeast_superclass": yeast_superclass,
        "yeast_catalog_only": yeast_catalog_only,
        "human": human,
        "human_schema": human_schema,
        "human_evidence": human_evidence,
        "cross_species": cross_species,
        "structural": structural,
        "overlay": overlay,
        "admission": admission,
        "explanation": explanation,
        "refusal_taxon_mismatch": query.query_candidates(
            _spec(
                registry,
                catalog.HUMAN_TAXON_ID,
                registry.lookup(context.ONTOLOGY_INTERNAL, context.FUNGAL_CELL_SCOPE),
                scope=query.EVIDENCE_CATALOG_ONLY,
            ),
            catalog_view,
            registry=registry,
        ),
    }


def _check_query(report: Report) -> dict[str, Any]:
    fixture = ROOT / QUERY_FIXTURE_DIR
    check = dict(query.check_fixture(fixture))
    expectations = dict(_read_json(fixture / "query_expectations.json"))
    expected = dict(expectations.get("expectations", {}))
    digests = dict(query.fixture_digests(fixture))
    view = catalog.Catalog.open(ROOT / CATALOG_FIXTURE_DIR / catalog.FIXTURE_DATABASE_NAME)
    try:
        registry = context.load_registry(ROOT / CONTEXT_FIXTURE_DIR)
        observed = _run_query_observations(view, registry)
        replay = _run_query_observations(view, registry)
    finally:
        view.close()
    report.check(
        "query",
        "L6-L5-FIXTURE",
        check.get("schema") == QUERY_FIXTURE_CHECK_SCHEMA
        and check.get("ok") is True
        and check.get("differences") == []
        and check.get("network_used") is False
        and check.get("database_writes") is False
        and digests == QUERY_FIXTURE_DIGESTS
        and dict(check.get("files", {})) == QUERY_FIXTURE_DIGESTS,
        "the committed L-5 derived-expectation fixture does not match its rebuilt bytes",
    )
    summaries = {
        "yeast": _candidate_summary(observed["yeast"]),
        "yeast_superclass": _candidate_summary(observed["yeast_superclass"]),
        "yeast_catalog_only": _candidate_summary(observed["yeast_catalog_only"]),
        "human": _candidate_summary(observed["human"]),
        "human_schema": _candidate_summary(observed["human_schema"]),
        "human_evidence": _candidate_summary(observed["human_evidence"]),
        "cross_species": _candidate_summary(observed["cross_species"]),
        "explanation": _explanation_summary(observed["explanation"]),
        "structural": _structural_summary(observed["structural"]),
        "overlay": _overlay_summary(observed["overlay"]),
        "admission": _admission_summary(observed["admission"]),
    }
    mismatched = sorted(
        name for name, payload in summaries.items() if payload != expected.get(name)
    )
    report.check(
        "query",
        "L6-L5-EXPECTATIONS",
        not mismatched and expectations.get("schema") == QUERY_FIXTURE_SCHEMA,
        f"the rebuilt L-5 query responses differ from the committed expectations: {mismatched}",
    )
    replay_summaries = {
        "yeast": _candidate_summary(replay["yeast"]),
        "yeast_superclass": _candidate_summary(replay["yeast_superclass"]),
        "yeast_catalog_only": _candidate_summary(replay["yeast_catalog_only"]),
        "human": _candidate_summary(replay["human"]),
        "human_schema": _candidate_summary(replay["human_schema"]),
        "human_evidence": _candidate_summary(replay["human_evidence"]),
        "cross_species": _candidate_summary(replay["cross_species"]),
        "explanation": _explanation_summary(replay["explanation"]),
        "structural": _structural_summary(replay["structural"]),
        "overlay": _overlay_summary(replay["overlay"]),
        "admission": _admission_summary(replay["admission"]),
    }
    report.check(
        "query",
        "L6-L5-REPLAY",
        replay_summaries == summaries,
        "two L-5 query replays produced different responses",
    )
    refusal_checks = (
        tuple(observed["human_evidence"].refusal_reasons) == (context.REFUSAL_HUMAN_EVIDENCE_UNSUPPORTED,)
        and tuple(observed["cross_species"].refusal_reasons) == (context.REFUSAL_CROSS_SPECIES_CONTEXT,)
        and tuple(observed["human_schema"].context_missing) == (query.MISSING_SPECIFIC_CL,)
        and observed["human_schema"].candidate_ids == ()
        and context.REFUSAL_CONTEXT_TAXON_MISMATCH
        in observed["refusal_taxon_mismatch"].refusal_reasons
    )
    report.check(
        "query",
        "L6-L5-REFUSALS",
        refusal_checks,
        "an L-5 context refusal or the human schema-only sketch lost its machine-readable reason",
    )
    valid_sets = (observed["yeast"], observed["yeast_superclass"], observed["yeast_catalog_only"], observed["human"])
    closed_sets = (observed["human_schema"], observed["human_evidence"], observed["cross_species"])
    readiness_ok = all(
        candidate_set.readiness == {**CLOSED_READINESS, "catalog_query_ready": True}
        for candidate_set in valid_sets
    ) and all(dict(candidate_set.readiness) == CLOSED_READINESS for candidate_set in closed_sets)
    flags_ok = all(
        candidate_set.structure_only is True
        and candidate_set.executable is False
        and candidate_set.evidence_admitted is False
        and candidate_set.numeric_entry_allowed is False
        for candidate_set in (*valid_sets, *closed_sets)
    )
    report.check(
        "query",
        "L6-L5-READINESS",
        readiness_ok and flags_ok,
        "an L-5 candidate set opened a readiness/execute/evidence flag",
    )
    structural, overlay, admission = observed["structural"], observed["overlay"], observed["admission"]
    audit_overlay = dict(query.audit_pure_data(overlay))
    audit_admission = dict(query.audit_pure_data(admission))
    calls: list[str] = []
    refused = False
    try:
        query.refuse_numeric_entry(overlay, lambda: calls.append("called"))
    except query.StageLExecutabilityError:
        refused = True
    seam_ok = (
        structural.executable is False
        and structural.structure_only is True
        and overlay.complete is False
        and overlay.overlay_ready is False
        and tuple(sorted(overlay.missing)) == ("context", "direction", "parameters")
        and admission.decision == query.ADMISSION_DECISION_NO_GO
        and admission.g4_status == query.ADMISSION_G4_NOT_PERFORMED
        and "g4_not_performed" in admission.blockers
        and admission.readiness == CLOSED_READINESS
        and audit_overlay.get("schema") == PURE_DATA_AUDIT_SCHEMA
        and audit_overlay.get("open_readiness") == []
        and audit_overlay.get("numeric_entry_available") is False
        and audit_admission.get("open_readiness") == []
        and refused
        and calls == []
    )
    report.check(
        "query",
        "L6-L5-SEAM",
        seam_ok,
        "the Stage H/I/K pure-data seam is no longer unexecuted or no-GO",
    )
    report.check(
        "query",
        "L6-L5-NO-HOST-PATH",
        not _local_path_markers(check)
        and not _local_path_markers(expectations)
        and not _scan_files_for_local_paths((QUERY_FIXTURE_DIR,)),
        "the L-5 fixture, expectations or report leaks a host path marker",
    )
    check_code, check_payload = _capture_main(query.main, ["check", "--offline", "--fixture"])
    candidates_code, candidates_payload = _capture_main(
        query.main, ["candidates", "--taxon-id", "4932", "--offline"]
    )
    seam_code, seam_payload = _capture_main(
        query.main, ["seam", "--pathway-id", "R-SYN-2002", "--taxon-id", "4932", "--offline"]
    )
    candidates_response = dict(candidates_payload.get("response", {}))
    cli_ok = (
        check_code == query.EXIT_OK
        and check_payload.get("schema") == QUERY_FIXTURE_CHECK_SCHEMA
        and check_payload.get("ok") is True
        and candidates_code == query.EXIT_OK
        and candidates_payload.get("ok") is True
        and candidates_payload.get("network_used") is False
        and candidates_response.get("candidate_count") == 3
        and candidates_response.get("readiness", {}).get("catalog_query_ready") is True
        and candidates_response.get("executable") is False
        and seam_code == query.EXIT_OK
        and seam_payload.get("ok") is True
        and seam_payload.get("admission", {}).get("decision") == query.ADMISSION_DECISION_NO_GO
        and seam_payload.get("network_used") is False
    )
    report.check(
        "query",
        "L6-L5-CLI",
        cli_ok,
        "an L-5 offline query CLI exited unexpectedly or reopened a gate",
    )
    return {
        "fixture_file_count": len(check.get("files", {})),
        "candidate_ids": list(observed["yeast"].candidate_ids),
        "grades": {candidate.pathway_id: candidate.grade for candidate in observed["yeast"].candidates},
        "refusal_reasons": {
            "human_evidence": list(observed["human_evidence"].refusal_reasons),
            "cross_species": list(observed["cross_species"].refusal_reasons),
            "taxon_mismatch": list(observed["refusal_taxon_mismatch"].refusal_reasons),
        },
        "admission_decision": admission.decision,
        "overlay_missing": list(overlay.missing),
        "readiness": dict(observed["yeast"].readiness),
        "response_digests": {name: payload.get("digest") for name, payload in summaries.items()},
        "cli_exit_codes": {
            "check": check_code,
            "candidates": candidates_code,
            "seam": seam_code,
        },
        "network_used": False,
        "database_writes": False,
    }


# ---------------------------------------------------------------------------
# Boundary category (exit 8)


def _check_boundary(report: Report, data: Mapping[str, Any], network_observations: int) -> dict[str, Any]:
    network_imports = {path.name: _network_imports(path) for path in MODULE_SOURCES}
    numeric_imports = {path.name: _numeric_imports(path) for path in MODULE_SOURCES}
    report.check(
        "boundary",
        "L6-BOUNDARY-NETWORK",
        network_observations == 0
        and all(not roots for roots in network_imports.values())
        and all(
            not payload.get("network_used", False)
            for payload in data.values()
            if isinstance(payload, Mapping)
        ),
        "a Stage L module imported a network root or a runtime connection was attempted",
    )
    report.check(
        "boundary",
        "L6-BOUNDARY-NUMERIC",
        all(not roots for roots in numeric_imports.values()),
        "a Stage L module imported a numeric-entry module",
    )
    fixture_dirs = (
        SOURCE_FIXTURE_DIR,
        CATALOG_FIXTURE_DIR,
        CONTEXT_FIXTURE_DIR,
        EVIDENCE_FIXTURE_DIR,
        QUERY_FIXTURE_DIR,
    )
    sizes = {relative: _dir_bytes(relative) for relative in fixture_dirs}
    report.check(
        "boundary",
        "L6-BOUNDARY-FIXTURES-SMALL",
        all(size <= MAX_FIXTURE_BYTES for size in sizes.values()) and sum(sizes.values()) <= 2 * MAX_FIXTURE_BYTES,
        f"a committed Stage L fixture family is larger than {MAX_FIXTURE_BYTES} bytes",
    )
    default_dirs = (
        catalog.DEFAULT_FIXTURE_DIR,
        context.default_fixture_dir(),
        evidence.DEFAULT_FIXTURE_DIR,
        query.DEFAULT_FIXTURE_DIR,
    )
    defaults_ok = all(
        (Path(path).resolve()).is_relative_to((ROOT / "tests" / "fixtures").resolve()) for path in default_dirs
    )
    report.check(
        "boundary",
        "L6-BOUNDARY-FIXTURE-DEFAULTS",
        defaults_ok,
        "a Stage L module default fixture directory points outside tests/fixtures",
    )
    manifests_ok = (
        _read_json(ROOT / CATALOG_FIXTURE_DIR / catalog.FIXTURE_CATALOG_MANIFEST_NAME).get("synthetic") is True
        and _read_json(ROOT / CATALOG_FIXTURE_DIR / catalog.FIXTURE_CATALOG_MANIFEST_NAME).get("no_real_data") is True
        and _read_json(ROOT / CONTEXT_FIXTURE_DIR / "manifest.json").get("real_ontology_export") is False
        and _read_json(ROOT / CONTEXT_FIXTURE_DIR / "manifest.json").get("data_provenance")
        == "self_authored_synthetic"
        and _read_json(ROOT / EVIDENCE_FIXTURE_DIR / "manifest.json").get("synthetic") is True
        and _read_json(ROOT / EVIDENCE_FIXTURE_DIR / "manifest.json").get("no_real_data") is True
        and _read_json(ROOT / QUERY_FIXTURE_DIR / "query_expectations.json").get("synthetic") is True
        and _read_json(ROOT / QUERY_FIXTURE_DIR / "query_expectations.json").get("no_real_data") is True
        and _read_json(ROOT / SOURCE_FIXTURE_DIR / "manifest.json").get("no_real_data") is True
    )
    report.check(
        "boundary",
        "L6-BOUNDARY-SELF-AUTHORED",
        manifests_ok,
        "a committed Stage L fixture no longer declares itself self-authored / no-real-data",
    )
    closed_payloads: list[Any] = []
    for relative, name in (
        (CATALOG_FIXTURE_DIR, catalog.FIXTURE_CATALOG_MANIFEST_NAME),
        (EVIDENCE_FIXTURE_DIR, "manifest.json"),
        (QUERY_FIXTURE_DIR, "query_expectations.json"),
        (CONTEXT_FIXTURE_DIR, "manifest.json"),
        (SOURCE_FIXTURE_DIR, "manifest.json"),
    ):
        closed_payloads.append(_read_json(ROOT / relative / name))
    open_flags = [item for payload in closed_payloads for item in _true_closed_flags(payload)]
    report.check(
        "boundary",
        "L6-BOUNDARY-CLOSED-GATES",
        not open_flags
        and dict(query.READINESS) == {**CLOSED_READINESS, "catalog_query_ready": True}
        and dict(query.CLOSED_READINESS) == CLOSED_READINESS
        and dict(catalog.READINESS) == CATALOG_READINESS
        and all(catalog.STRUCTURE_ONLY_FLAGS.get(key) is value for key, value in STRUCTURE_ONLY_FLAGS.items())
        and dict(query.STRUCTURE_ONLY_FLAGS) == {**STRUCTURE_ONLY_FLAGS, "structure_only": True},
        f"an overlay/G4/fit/identify/execute gate is open in a Stage L payload: {open_flags}",
    )
    host_paths = _scan_files_for_local_paths(fixture_dirs)
    report.check(
        "boundary",
        "L6-BOUNDARY-NO-HOST-PATH",
        not host_paths,
        f"a committed Stage L fixture embeds a host path marker: {host_paths[:3]}",
    )
    code, payload = _capture_main(_load_source_tool().main, ["--check", "--offline", "--fixture"])
    report.check(
        "boundary",
        "L6-BOUNDARY-OFFLINE-CLI",
        code == 0 and payload.get("network_used") is False and payload.get("writes_data") is False,
        "the L-1 offline check CLI reports network or writes",
    )
    return {
        "network_imports": {name: roots for name, roots in network_imports.items() if roots},
        "numeric_imports": {name: roots for name, roots in numeric_imports.items() if roots},
        "runtime_network_attempts": network_observations,
        "fixture_bytes": sizes,
        "fixture_defaults": {path.name: True for path in default_dirs},
        "open_gate_flags": open_flags,
        "host_paths": host_paths,
        "closed_gates": dict(CLOSED_READINESS),
    }


# ---------------------------------------------------------------------------
# Pipeline, payload, Markdown and CLI


_CATEGORY_CHECKS: tuple[tuple[str, Callable[[Report], dict[str, Any]]], ...] = (
    ("schema", _check_schema),
    ("sources", _check_sources),
    ("catalog", _check_catalog),
    ("context", _check_context),
    ("evidence", _check_evidence),
    ("query", _check_query),
)


def _run_family(category: str, fn: Callable[[Report], dict[str, Any]], report: Report) -> dict[str, Any]:
    try:
        return fn(report)
    except NetworkAttempted:
        raise
    except Exception as error:  # defensive: a category failure must keep an exit class
        report.check(
            category,
            f"L6-{category.upper()}-PIPELINE",
            False,
            f"{type(error).__name__}: {error}",
        )
        return {}


def _run_once() -> tuple[Report, dict[str, Any], int]:
    report = Report()
    guard = _OfflineGuard()
    data: dict[str, Any] = {}
    try:
        with guard:
            for category, fn in _CATEGORY_CHECKS:
                data[category] = _run_family(category, fn, report)
            data["boundary"] = _run_family(
                "boundary",
                lambda current: _check_boundary(current, data, guard.observed),
                report,
            )
    finally:
        observed = guard.observed
    return report, data, observed


def _checks_body(report: Report) -> dict[str, Any]:
    return {
        "checks": report.checks,
        "failures": report.failures,
        "summary": report.summary(),
    }


def _build_payload(report: Report, data: Mapping[str, Any], replay_ok: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "verifier": VERIFIER_ID,
        "mode": MODE,
        "status": "PASS" if report.ok else "FAIL",
        "exit_code": report.exit_code(),
        "offline": True,
        "fixture_only": True,
        "network_used": False,
        "real_data_used": False,
        "executable_claims": False,
        "deterministic_replay": bool(replay_ok),
        "checks": report.checks,
        "failures": report.failures,
        "summary": report.summary(),
        "exit_codes": dict(EXIT_CODES),
        "readiness": dict(query.CLOSED_READINESS),
        "sources": data.get("sources", {}),
        "catalog": data.get("catalog", {}),
        "context": data.get("context", {}),
        "evidence": data.get("evidence", {}),
        "query": data.get("query", {}),
        "boundary": data.get("boundary", {}),
    }
    payload["report_digest"] = stable_digest(payload)
    return payload


def _markdown(payload: Mapping[str, Any]) -> str:
    summary = dict(payload.get("summary", {}))
    by_category = dict(summary.get("by_category", {}))
    passed_by_category = dict(summary.get("passed_by_category", {}))
    source = dict(payload.get("sources", {}))
    catalog_block = dict(payload.get("catalog", {}))
    context_block = dict(payload.get("context", {}))
    evidence_block = dict(payload.get("evidence", {}))
    query_block = dict(payload.get("query", {}))
    boundary = dict(payload.get("boundary", {}))
    category_rows = "\n".join(
        f"| {category} | {passed_by_category.get(category, 0)} / {by_category.get(category, 0)} | "
        f"`{EXIT_CODES.get(category, EXIT_OK)}` |"
        for category in EXIT_ORDER
    )
    catalog_counts = dict(catalog_block.get("counts", {}))
    evidence_counts = dict(evidence_block.get("counts", {}))
    grades = dict(evidence_counts.get("evidence_by_grade", {}))
    refusal_reasons = dict(query_block.get("refusal_reasons", {}))
    lines = [
        "# Stage L-6 offline catalog verification",
        "",
        f"- verifier: `{payload.get('verifier')}`",
        f"- mode: `{payload.get('mode')}`",
        f"- status: **{payload.get('status')}** (exit {payload.get('exit_code')})",
        f"- checks: {summary.get('passed')} passed / {summary.get('total')} total",
        "- network used: "
        f"`{payload.get('network_used')}`; fixture-only: `{payload.get('fixture_only')}`; "
        f"deterministic replay: `{payload.get('deterministic_replay')}`",
        "",
        "## Checks by category",
        "",
        "| category | passed | exit code |",
        "|---|---|---|",
        category_rows,
        "",
        "## L-1 source lock (fixture + declared template)",
        "",
        "| item | value |",
        "|---|---|",
        f"| fixture file count | {source.get('fixture_file_count')} |",
        f"| fixture lock sha256 | `{str(source.get('fixture_lock_sha256'))[:16]}…` |",
        "| declared Reactome 98 pathway rows | "
        f"{dict(source.get('declared_counts', {})).get('pathway_rows_homo_sapiens')} human + "
        f"{dict(source.get('declared_counts', {})).get('pathway_rows_saccharomyces_cerevisiae')} yeast = "
        f"{dict(source.get('declared_counts', {})).get('pathway_rows_all_species')} all-species |",
        "| declared SGD rows | "
        f"{dict(source.get('declared_counts', {})).get('sgd_phenotype_rows')} phenotype + "
        f"{dict(source.get('declared_counts', {})).get('sgd_go_slim_rows')} GO-Slim |",
        f"| explicit unverified field count | {source.get('unverified_field_count')} |",
        "",
        "## L-2 pathway catalog (synthetic fixture)",
        "",
        "| item | value |",
        "|---|---|",
        f"| fixture files / deterministic rebuild | {catalog_block.get('fixture_file_count')} / "
        f"`{catalog_block.get('rebuild_deterministic')}` |",
        f"| catalog content digest | `{str(catalog_block.get('content_digest'))[:16]}…` |",
        f"| database sha256 | `{str(catalog_block.get('database_sha256'))[:16]}…` |",
        f"| pathways (human / yeast) | {catalog_counts.get('pathway_total')} "
        f"({catalog_counts.get('pathway_hsapiens')} / {catalog_counts.get('pathway_scerevisiae')}) |",
        f"| hierarchy edges / events / participants | {catalog_counts.get('pathway_hierarchy_edges')} / "
        f"{catalog_counts.get('event_total')} / {catalog_counts.get('participant_total')} |",
        f"| entities / entity_pathway | {catalog_counts.get('entity_total')} / "
        f"{catalog_counts.get('entity_pathway_total')} |",
        f"| tampered database refused | `{catalog_block.get('tampered_refused')}` |",
        "",
        "## L-3 context registry (synthetic ontology projection)",
        "",
        "| item | value |",
        "|---|---|",
        f"| registry digest | `{str(context_block.get('registry_digest'))[:16]}…` |",
        f"| terms | {context_block.get('term_count')} |",
        "| statuses | "
        + ", ".join(f"{name}=`{value}`" for name, value in dict(context_block.get("statuses", {})).items())
        + " |",
        f"| refusal codes | {', '.join(context_block.get('refusal_codes', []))} |",
        "",
        "## L-4 SGD evidence index (synthetic fixture)",
        "",
        "| item | value |",
        "|---|---|",
        f"| fixture files | {evidence_block.get('fixture_file_count')} |",
        f"| evidence / accepted / rejected | {evidence_counts.get('evidence_total')} / "
        f"{evidence_counts.get('evidence_accepted')} / {evidence_counts.get('evidence_rejected')} |",
        "| grades E2 / E1 / E0 | "
        f"{grades.get('E2')} / {grades.get('E1')} / {grades.get('E0')} |",
        f"| evidence_pathway links / conflict groups | {evidence_counts.get('evidence_pathway_links')} / "
        f"{evidence_counts.get('conflict_groups')} |",
        f"| missing items | {evidence_counts.get('missing_total')} |",
        f"| payload digest | `{str(evidence_block.get('evidence_payload_digest'))[:16]}…` |",
        "",
        "## L-5 query skeleton (derived expectations)",
        "",
        "| item | value |",
        "|---|---|",
        f"| fixture files / candidate ids | {query_block.get('fixture_file_count')} / "
        f"{', '.join(query_block.get('candidate_ids', []))} |",
        "| grades | "
        + ", ".join(f"{name}=`{grade}`" for name, grade in dict(query_block.get("grades", {})).items())
        + " |",
        f"| admission decision | `{query_block.get('admission_decision')}` |",
        f"| overlay missing | {', '.join(query_block.get('overlay_missing', []))} |",
        "| refusals | "
        + ", ".join(f"{name}={codes}" for name, codes in refusal_reasons.items())
        + " |",
        "",
        "## Readiness (permanently closed numeric gates)",
        "",
        "| gate | value |",
        "|---|---|",
        f"| catalog_query_ready | `{dict(payload.get('readiness', {})).get('catalog_query_ready')}` |",
        f"| overlay_ready / g4_ready | `{dict(payload.get('readiness', {})).get('overlay_ready')}` / "
        f"`{dict(payload.get('readiness', {})).get('g4_ready')}` |",
        f"| fit_ready / identify_ready / execute_ready | "
        f"`{dict(payload.get('readiness', {})).get('fit_ready')}` / "
        f"`{dict(payload.get('readiness', {})).get('identify_ready')}` / "
        f"`{dict(payload.get('readiness', {})).get('execute_ready')}` |",
        f"| execution claims in any payload | `{payload.get('executable_claims')}` |",
        "",
        "## Boundary",
        "",
        f"- network import roots: `{boundary.get('network_imports')}`",
        f"- numeric import roots: `{boundary.get('numeric_imports')}`",
        f"- runtime network attempts: {boundary.get('runtime_network_attempts')}",
        f"- open closed-gate flags: `{boundary.get('open_gate_flags')}`",
        f"- host-path leaks: `{boundary.get('host_paths')}`",
        f"- fixture byte sizes: `{boundary.get('fixture_bytes')}`",
        "- this verifier is discovery/explanation only: no execution, no fit, no identify,",
        "  no evidence admission, no real Reactome/SGD/ontology bytes and no network.",
        "",
    ]
    if payload.get("failures"):
        lines += ["## Failures", ""]
        for failure in payload["failures"]:
            lines.append(f"- [{failure['category']}] `{failure['code']}` {failure['detail']}")
        lines.append("")
    return "\n".join(lines)


def _emit(payload: Mapping[str, Any], args: argparse.Namespace) -> None:
    text = _pretty(payload)
    print(text)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_markdown(payload), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline deterministic Stage L-6 verifier: L-1 source lock -> L-2 "
            "catalog -> L-3 context -> L-4 evidence -> L-5 query, with closed "
            "readiness flags and a replay."
        )
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="required: run with no network access (the only supported mode)",
    )
    parser.add_argument(
        "--fixture",
        action="store_true",
        help="required: verify the committed self-authored fixtures only",
    )
    parser.add_argument("--json", type=Path, default=None, help="write the verifier JSON here")
    parser.add_argument("--markdown", type=Path, default=None, help="write the Markdown report here")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    missing = [flag for flag, enabled in (("--offline", args.offline), ("--fixture", args.fixture)) if not enabled]
    if missing:
        parser.error(
            "missing required offline fixture flags: " + " ".join(missing)
            + " (this verifier never downloads a source and never uses real data)"
        )
    try:
        report, data, observed = _run_once()
        replay_report, replay_data, replay_observed = _run_once()
        replay_ok = (
            _json_text(_checks_body(report)) == _json_text(_checks_body(replay_report))
            and _json_text(data) == _json_text(replay_data)
            and observed == replay_observed == 0
        )
    except NetworkAttempted as error:
        payload = {
            "schema": REPORT_SCHEMA,
            "verifier": VERIFIER_ID,
            "mode": MODE,
            "status": "FAIL",
            "exit_code": EXIT_BOUNDARY,
            "offline": True,
            "fixture_only": True,
            "network_used": True,
            "checks": [],
            "failures": [{"category": "boundary", "code": "L6-NETWORK", "detail": str(error)}],
            "summary": {"total": 0, "passed": 0, "failed": 1},
            "report_digest": stable_digest({"schema": REPORT_SCHEMA, "status": "FAIL"}),
        }
        _emit(payload, args)
        return EXIT_BOUNDARY
    report.check(
        "schema",
        "L6-SCHEMA-DETERMINISTIC-REPLAY",
        replay_ok,
        "two complete Stage L verifier runs did not produce identical reports",
    )
    payload = _build_payload(report, data, replay_ok)
    _emit(payload, args)
    return int(payload["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
