"""Stage L-5 context query and Stage H/I/K pure-data seam tests.

The tests pin the guarantees of the Stage L-5 query skeleton (design
``docs/design/stage-l-pathway-catalog-and-cell-superclasses.md`` §3, §5, §6, §9):

* a context is validated against the Stage L-3 ontology projection *and* the
  Stage L-2 catalog species scope; only 9606/4932 are admitted, a mixed species
  batch is ``CROSS_SPECIES_CONTEXT`` and yeast/human taxon/anatomy mismatches and
  the unsupported human evidence request keep their machine-readable refusals;
* a valid yeast context returns structural candidates with E0-E2 grades, exact
  accepted evidence ids, conflicts and missing items; a ``catalog_only`` scope
  never admits SGD evidence and the human context is E0 with explicit
  ``human_evidence_missing``;
* the human schema skeleton returns status/missing only and never fabricates a
  candidate; a refused context returns an empty candidate set with refusal
  reasons;
* superclass expansion only widens retrieval: the response carries
  ``matched_via_superclass=true`` and expanded cell-class ids, and no evidence,
  readiness or executability is inherited;
* ``explain_candidate`` shows the exact source ids, hierarchy, mapping method,
  grade, missing, conflicts, license and source; refused/conflicted rows stay
  refused/conflicted and no evidence row is invented;
* the optional Stage L-4 normalized evidence index is adapted without importing
  the concurrent module;
* the Stage H/I/K seam is pure data: a ``StructuralCandidate`` is unexecuted,
  the ``OverlaySkeleton`` misses direction/parameters/context, the
  ``AdmissionProposal`` is always ``NO_GO`` (an upstream G4 claim is not
  accepted) and no numeric entry is reachable or called;
* every response carries the design §6 readiness record (only
  ``catalog_query_ready`` may be true, and only after a successful catalog
  query), ``executable``/``evidence_admitted``/``numeric_entry_allowed`` are
  false, the query is deterministic, offline and never writes a database;
* the offline query fixture is small, synthetic and byte-pinned.

The committed Stage L-2/L-3 fixtures are never modified: negative cases only
read them, monkeypatch in memory or copy the derived query fixture into a
temporary directory.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cytoweave.errors import ContractError

import cytoweave.stage_l_catalog as catalog_module
import cytoweave.stage_l_context as context_module
import cytoweave.stage_l_query as query


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_l_query"
CATALOG_DB = ROOT / "tests" / "fixtures" / "stage_l_catalog" / "catalog.sqlite"
CONTEXT_FIXTURES = ROOT / "tests" / "fixtures" / "stage_l_context"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_l_query.py"

SHA256_TEXT = "0123456789abcdef"

#: Pinned digests of the committed self-authored CC0 query fixture.  A change
#: means the derived expectations were regenerated deliberately.
PINNED_FIXTURE_DIGESTS = {
    "README.md": "856b870b0ffccf7c2a616a89970458c719935a79753834d693afdd84e2a44744",
    "query_expectations.json": "9aef5e6be7e298e2e684472f061ac45eec26ecb8dfcf902ca40c41e169201f56",
}

#: Modules a pure offline query layer must never import (numeric entry included).
NETWORK_MODULES = frozenset(
    {"socket", "ssl", "http", "urllib", "ftplib", "requests", "aiohttp", "httpx", "asyncio"}
)
NUMERIC_MODULES = frozenset(
    {
        "numpy",
        "scipy",
        "cytoweave.simulate",
        "cytoweave.compile",
        "cytoweave.fit",
        "cytoweave.identify",
        "cytoweave.execute",
        "cytoweave.stage_j_model",
        "cytoweave.stage_k_model",
        "cytoweave.stage_j_gate",
        "cytoweave.stage_k_gate",
    }
)

REGISTRY = context_module.load_registry(CONTEXT_FIXTURES)
VERSIONS = dict(REGISTRY.versions)

EXPECTED_READINESS = {
    "catalog_query_ready": True,
    "overlay_ready": False,
    "g4_ready": False,
    "fit_ready": False,
    "identify_ready": False,
    "execute_ready": False,
}
CLOSED_READINESS = {key: False for key in EXPECTED_READINESS}


# ---------------------------------------------------------------------------
# Helpers


def term(ontology: str, term_id: str) -> context_module.OntologyTerm:
    resolved = REGISTRY.lookup(ontology, term_id)
    assert resolved is not None
    return resolved


CELL_YEAST = term(context_module.ONTOLOGY_INTERNAL, context_module.YEAST_CELL_SCOPE)
CELL_FUNGAL = term(context_module.ONTOLOGY_INTERNAL, context_module.FUNGAL_CELL_SCOPE)
CELL_GENERIC = term(context_module.ONTOLOGY_INTERNAL, context_module.GENERIC_EUKARYOTIC_SCOPE)
CELL_HUMAN = term(context_module.ONTOLOGY_CL, "CL:9000001")
CELL_SCHEMA = term(context_module.ONTOLOGY_CL, context_module.CL_SCHEMA_PLACEHOLDER)
TISSUE_HUMAN = term(context_module.ONTOLOGY_UBERON, "UBERON:9000001")
TISSUE_NON_HUMAN = term(context_module.ONTOLOGY_UBERON, "UBERON:9000002")


def make_spec(**overrides) -> context_module.CellContextSpec:
    payload = {
        "taxon_id": catalog_module.YEAST_TAXON_ID,
        "cell_class": CELL_YEAST,
        "anatomy": None,
        "strain_or_line": None,
        "evidence_scope": query.EVIDENCE_SGD,
        "ontology_versions": dict(VERSIONS),
    }
    payload.update(overrides)
    return context_module.CellContextSpec(**payload)


def human_spec(**overrides) -> context_module.CellContextSpec:
    payload = {
        "taxon_id": catalog_module.HUMAN_TAXON_ID,
        "cell_class": CELL_HUMAN,
        "anatomy": TISSUE_HUMAN,
        "strain_or_line": None,
        "evidence_scope": query.EVIDENCE_CATALOG_ONLY,
        "ontology_versions": dict(VERSIONS),
    }
    payload.update(overrides)
    return context_module.CellContextSpec(**payload)


def evidence_record(
    evidence_id: str,
    *,
    grade: str = "E1",
    status: str = "accepted",
    source: str = "SGD",
    accession: str | None = "S0000001",
    method: str | None = "gene_entity_membership",
    citation: str | None = "PMID:99999991",
    conditions: str | None = None,
    conflict_group: str | None = None,
    confidence: float | None = 0.8,
) -> dict[str, object]:
    return {
        "evidence_id": evidence_id,
        "source": source,
        "accession": accession,
        "grade": grade,
        "citation": citation,
        "conditions": conditions,
        "conflict_group": conflict_group,
        "method": method,
        "confidence": confidence,
        "status": status,
    }


@contextlib.contextmanager
def temporary_query_fixture():
    with tempfile.TemporaryDirectory(prefix="stage_l_query_fixture_") as temporary:
        target = Path(temporary) / "stage_l_query"
        shutil.copytree(FIXTURES, target)
        yield target


def _expect_contract_error(callable_, *args, **kwargs) -> ContractError:
    try:
        callable_(*args, **kwargs)
    except ContractError as exc:
        return exc
    raise AssertionError("expected a ContractError")


def _json_safe(payload) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


class _CatalogCase(unittest.TestCase):
    """Base class opening the committed catalog fixture once per class."""

    catalog: catalog_module.Catalog

    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = catalog_module.Catalog.open(CATALOG_DB)
        cls.yeast = make_spec()
        cls.human = human_spec()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.catalog.close()

    def query(self, spec=None, filters=None, **kwargs) -> query.CandidateSet:
        return query.query_candidates(
            self.yeast if spec is None else spec,
            self.catalog,
            filters,
            registry=REGISTRY,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Offline fixture integrity


class FixtureIntegrityTests(unittest.TestCase):
    def test_committed_fixture_matches_rebuilt_bytes(self):
        report = query.check_fixture(FIXTURES)
        self.assertTrue(report["ok"], report["differences"])
        self.assertEqual(report["fixture_id"], query.FIXTURE_ID)
        self.assertEqual(report["fixture_version"], query.FIXTURE_VERSION)
        self.assertEqual(report["differences"], [])
        self.assertFalse(report["network_used"])
        self.assertFalse(report["database_writes"])

    def test_pinned_digests(self):
        self.assertEqual(query.fixture_digests(FIXTURES), PINNED_FIXTURE_DIGESTS)

    def test_payload_rebuild_is_deterministic(self):
        first = query.build_fixture_payload()
        second = query.build_fixture_payload()
        self.assertEqual(first, second)
        self.assertEqual(sorted(first), sorted(query.FIXTURE_FILES))

    def test_fixture_is_small_synthetic_and_derived(self):
        payload = query.build_fixture_payload()
        total = sum(len(raw) for raw in payload.values())
        self.assertLessEqual(total, 32_768)
        document = json.loads(payload[query.FIXTURE_EXPECTATIONS_FILE])
        self.assertIs(document["synthetic"], True)
        self.assertIs(document["no_real_data"], True)
        self.assertIs(document["network_used"], False)
        self.assertEqual(document["schema"], query.QUERY_FIXTURE_SCHEMA)
        # The derived expectations pin the committed L-2/L-3 dependencies.
        self.assertEqual(
            document["dependencies"]["catalog"]["database_sha256"],
            catalog_module.sha256_file(CATALOG_DB),
        )
        self.assertEqual(
            document["dependencies"]["ontology"]["registry_digest"], REGISTRY.digest
        )
        self.assertEqual(
            document["dependencies"]["ontology"]["fixture_id"], context_module.FIXTURE_ID
        )

    def test_fixture_pins_readiness_and_seam(self):
        document = json.loads((FIXTURES / query.FIXTURE_EXPECTATIONS_FILE).read_text(encoding="utf-8"))
        expectations = document["expectations"]
        self.assertEqual(expectations["readiness"], EXPECTED_READINESS)
        self.assertEqual(expectations["closed_readiness"], CLOSED_READINESS)
        overlay = expectations["overlay"]
        self.assertEqual(set(overlay["missing"]), {"direction", "parameters", "context"})
        self.assertIs(overlay["complete"], False)
        self.assertIs(overlay["overlay_ready"], False)
        admission = expectations["admission"]
        self.assertEqual(admission["decision"], "NO_GO")
        self.assertEqual(admission["g4_status"], query.ADMISSION_G4_NOT_PERFORMED)
        self.assertEqual(admission["readiness"], CLOSED_READINESS)

    def test_fixture_has_no_real_accessions(self):
        raw = (FIXTURES / query.FIXTURE_EXPECTATIONS_FILE).read_text(encoding="utf-8")
        for marker in ("R-HSA-", "R-SCE-", "ENSG", "ENSP"):
            self.assertNotIn(marker, raw)

    def test_tampered_fixture_is_reported(self):
        with temporary_query_fixture() as target:
            path = target / query.FIXTURE_EXPECTATIONS_FILE
            path.write_bytes(path.read_bytes() + b"\n")
            report = query.check_fixture(target)
            self.assertFalse(report["ok"])
            self.assertTrue(report["differences"])
            self.assertEqual(report["network_used"], False)

    def test_missing_fixture_directory_is_refused(self):
        with tempfile.TemporaryDirectory(prefix="stage_l_query_empty_") as temporary:
            _expect_contract_error(query.check_fixture, Path(temporary) / "absent")


# ---------------------------------------------------------------------------
# Context resolution against the catalog


class ContextResolutionTests(_CatalogCase):
    def test_valid_yeast_context(self):
        resolution = query.resolve_context(self.yeast, self.catalog, registry=REGISTRY)
        self.assertEqual(resolution.status, context_module.STATUS_VALID)
        self.assertEqual(resolution.refusal_codes, ())
        self.assertFalse(resolution.matched_via_superclass)

    def test_valid_human_context(self):
        resolution = query.resolve_context(self.human, self.catalog, registry=REGISTRY)
        self.assertEqual(resolution.status, context_module.STATUS_VALID)
        self.assertEqual(resolution.evidence_scope, query.EVIDENCE_CATALOG_ONLY)

    def test_human_schema_only_context(self):
        resolution = query.resolve_context(
            make_spec(
                taxon_id=catalog_module.HUMAN_TAXON_ID,
                cell_class=CELL_SCHEMA,
                anatomy=None,
                evidence_scope=query.EVIDENCE_CATALOG_ONLY,
            ),
            self.catalog,
            registry=REGISTRY,
        )
        self.assertEqual(resolution.status, context_module.STATUS_SCHEMA_ONLY)
        self.assertTrue(resolution.context_scope.schema_only)

    def test_yeast_human_cell_class_is_taxon_mismatch(self):
        spec = make_spec(cell_class=CELL_HUMAN)
        resolution = query.resolve_context(spec, self.catalog, registry=REGISTRY)
        self.assertEqual(resolution.status, context_module.STATUS_REFUSED)
        self.assertIn(
            context_module.REFUSAL_CONTEXT_TAXON_MISMATCH, resolution.refusal_codes
        )

    def test_yeast_uberon_anatomy_is_anatomy_mismatch(self):
        resolution = query.resolve_context(
            make_spec(anatomy=TISSUE_HUMAN), self.catalog, registry=REGISTRY
        )
        self.assertEqual(resolution.status, context_module.STATUS_REFUSED)
        self.assertIn(
            context_module.REFUSAL_ANATOMY_TAXON_MISMATCH, resolution.refusal_codes
        )

    def test_yeast_context_requires_pilot_scope(self):
        resolution = query.resolve_context(
            make_spec(cell_class=CELL_GENERIC), self.catalog, registry=REGISTRY
        )
        self.assertEqual(resolution.status, context_module.STATUS_REFUSED)
        self.assertIn(
            context_module.REFUSAL_YEAST_SCOPE_REQUIRED, resolution.refusal_codes
        )

    def test_human_sgd_evidence_is_unsupported(self):
        resolution = query.resolve_context(
            human_spec(evidence_scope=query.EVIDENCE_SGD),
            self.catalog,
            registry=REGISTRY,
        )
        self.assertEqual(resolution.status, context_module.STATUS_REFUSED)
        self.assertIn(
            context_module.REFUSAL_HUMAN_EVIDENCE_UNSUPPORTED, resolution.refusal_codes
        )

    def test_mixed_species_batch_is_refused(self):
        resolutions = query.resolve_context_batch(
            [self.yeast, self.human], self.catalog, registry=REGISTRY
        )
        self.assertEqual(len(resolutions), 2)
        for resolution in resolutions:
            self.assertEqual(resolution.status, context_module.STATUS_REFUSED)
            self.assertEqual(
                resolution.refusal_codes,
                (context_module.REFUSAL_CROSS_SPECIES_CONTEXT,),
            )

    def test_batch_rejects_empty_and_invalid_input(self):
        _expect_contract_error(query.resolve_context_batch, (), self.catalog, registry=REGISTRY)
        _expect_contract_error(
            query.resolve_context_batch, ("not-a-spec",), self.catalog, registry=REGISTRY
        )

    def test_resolve_context_rejects_wrong_types(self):
        _expect_contract_error(query.resolve_context, "not-a-spec", self.catalog)
        _expect_contract_error(
            query.resolve_context, self.yeast, self.catalog, include_subclasses="yes"
        )

    def test_unknown_catalog_path_is_refused(self):
        with self.assertRaises(query.StageLQueryError) as caught:
            query.query_candidates(self.yeast, ROOT / "tests" / "fixtures" / "missing.sqlite")
        self.assertEqual(caught.exception.code, "CATALOG_NOT_VERIFIED")
        self.assertEqual(caught.exception.exit_code, query.EXIT_REFUSED)

    def test_species_scope_violation_is_refused(self):
        with mock.patch.object(
            self.catalog, "species", return_value=({"taxon_id": 4932, "scientific_name": "Saccharomyces cerevisiae"},)
        ):
            with self.assertRaises(query.StageLQueryError) as caught:
                query.resolve_context(self.yeast, self.catalog, registry=REGISTRY)
        self.assertEqual(caught.exception.code, "CATALOG_SPECIES_SCOPE_VIOLATION")

    def test_failed_integrity_catalog_is_refused(self):
        with mock.patch.object(self.catalog, "_report", {"ok": False}):
            with self.assertRaises(query.StageLQueryError) as caught:
                query.query_candidates(self.yeast, self.catalog)
        self.assertEqual(caught.exception.code, "CATALOG_NOT_VERIFIED")


# ---------------------------------------------------------------------------
# Candidate queries


class YeastQueryTests(_CatalogCase):
    def test_yeast_candidates_and_grades(self):
        response = self.query()
        self.assertEqual(response.schema, query.CANDIDATE_SET_SCHEMA)
        self.assertEqual(response.context_status, context_module.STATUS_VALID)
        self.assertEqual(response.taxon_id, catalog_module.YEAST_TAXON_ID)
        self.assertEqual(response.catalog_release, self.catalog.reactome_release)
        self.assertEqual(response.catalog_content_digest, self.catalog.content_digest)
        self.assertEqual(response.evidence_scope, query.EVIDENCE_SGD)
        self.assertEqual(response.candidate_count, 3)
        self.assertEqual(
            response.candidate_ids, ("R-SYN-2001", "R-SYN-2002", "R-SYN-2003")
        )
        by_id = {candidate.pathway_id: candidate for candidate in response.candidates}
        self.assertEqual(by_id["R-SYN-2001"].grade, "E2")
        self.assertEqual(by_id["R-SYN-2001"].evidence, ("E-SYN-2",))
        self.assertEqual(by_id["R-SYN-2002"].grade, "E1")
        self.assertEqual(by_id["R-SYN-2002"].evidence, ("E-SYN-1",))
        self.assertEqual(by_id["R-SYN-2002"].conflicts, ("E-SYN-4",))
        self.assertEqual(by_id["R-SYN-2002"].mapping_methods, ("gene_entity_membership",))
        self.assertEqual(by_id["R-SYN-2003"].grade, "E0")
        self.assertEqual(by_id["R-SYN-2003"].evidence, ())
        self.assertIn(query.MISSING_SGD_EVIDENCE, by_id["R-SYN-2003"].missing)
        self.assertIn(
            query.MISSING_EVENT_STRUCTURE, by_id["R-SYN-2001"].missing
        )
        self.assertEqual(by_id["R-SYN-2002"].missing, ())
        for candidate in response.candidates:
            self.assertFalse(candidate.matched_via_superclass)
        self.assertFalse(response.matched_via_superclass)
        self.assertEqual(response.expanded_cell_class_ids, ())
        self.assertEqual(response.refusal_reasons, ())
        self.assertEqual(response.missing, tuple(sorted(response.missing)))

    def test_yeast_candidates_hierarchy(self):
        response = self.query()
        by_id = {candidate.pathway_id: candidate for candidate in response.candidates}
        self.assertEqual(by_id["R-SYN-2001"].ancestors, ())
        self.assertEqual(by_id["R-SYN-2001"].child_ids, ("R-SYN-2002", "R-SYN-2003"))
        self.assertEqual(
            [item["pathway_id"] for item in by_id["R-SYN-2002"].ancestors],
            ["R-SYN-2001"],
        )
        self.assertEqual(
            by_id["R-SYN-2002"].ancestors[0]["name"], "Synthetic yeast pathway root B"
        )
        self.assertEqual(by_id["R-SYN-2002"].child_ids, ())

    def test_valid_query_readiness_is_design_section_6(self):
        response = self.query()
        self.assertEqual(dict(response.readiness), EXPECTED_READINESS)
        self.assertEqual(dict(response.readiness), query.READINESS)
        self.assertIs(response.structure_only, True)
        self.assertIs(response.executable, False)
        self.assertIs(response.evidence_admitted, False)
        self.assertIs(response.numeric_entry_allowed, False)

    def test_response_to_dict_is_json_safe_and_digested(self):
        response = self.query()
        payload = response.to_dict()
        _json_safe(payload)
        self.assertEqual(payload["digest"], response.digest)
        self.assertEqual(len(response.digest), 64)
        self.assertEqual(set(response.digest) - set(SHA256_TEXT), set())
        self.assertEqual(payload["candidate_count"], 3)
        self.assertEqual(payload["readiness"], EXPECTED_READINESS)
        self.assertTrue(payload["source"]["catalog_database_filename"])
        self.assertEqual(payload["evidence_index"], query.EVIDENCE_INDEX_CATALOG)

    def test_license_record_is_pinned_from_sidecar_manifest(self):
        response = self.query()
        license_payload = response.to_dict()["license"]
        self.assertEqual(license_payload["status"], "verified")
        self.assertEqual(license_payload["license_ids"], ["CC0-1.0"])
        self.assertEqual(license_payload["sidecar"], "catalog.manifest.json")
        self.assertTrue(license_payload["attributions"])
        # An evidence-source license is never assumed; it must be declared.
        for source in license_payload["evidence_source_licenses"]:
            self.assertEqual(source["source"], "SGD")
            self.assertEqual(source["status"], "unverified")
            self.assertIsNone(source["license_id"])

    def test_filters_search_top_level_ids_and_limit(self):
        searched = self.query(filters={"search": "child"})
        self.assertEqual(searched.candidate_ids, ("R-SYN-2002", "R-SYN-2003"))
        top = self.query(filters={"top_level_only": True})
        self.assertEqual(top.candidate_ids, ("R-SYN-2001",))
        selected = self.query(filters={"pathway_ids": ["R-SYN-2003", "R-SYN-2001"]})
        self.assertEqual(selected.candidate_ids, ("R-SYN-2001", "R-SYN-2003"))
        limited = self.query(filters={"limit": 1})
        self.assertEqual(limited.candidate_count, 1)
        self.assertTrue(limited.truncated)
        self.assertEqual(limited.candidate_ids, ("R-SYN-2001",))
        exact = self.query(filters={"limit": 3})
        self.assertFalse(exact.truncated)

    def test_filters_are_echoed_and_validated(self):
        filters = query.CandidateFilters(search="child", limit=1)
        response = self.query(filters=filters)
        self.assertEqual(
            dict(response.filters),
            {
                "search": "child",
                "pathway_ids": None,
                "top_level_only": False,
                "limit": 1,
            },
        )
        _expect_contract_error(self.query, filters={"unexpected": True})
        _expect_contract_error(self.query, filters={"limit": -1})
        _expect_contract_error(self.query, filters="not-a-filter")
        _expect_contract_error(query.CandidateFilters, limit=-1)

    def test_catalog_only_scope_never_admits_sgd_evidence(self):
        response = self.query(
            make_spec(evidence_scope=query.EVIDENCE_CATALOG_ONLY)
        )
        self.assertEqual(response.context_status, context_module.STATUS_VALID)
        self.assertEqual(response.evidence_scope, query.EVIDENCE_CATALOG_ONLY)
        self.assertEqual(response.candidate_count, 3)
        for candidate in response.candidates:
            self.assertEqual(candidate.grade, "E0")
            self.assertEqual(candidate.evidence, ())
            self.assertEqual(candidate.conflicts, ())
            self.assertEqual(candidate.evidence_rows, ())
            self.assertIn(query.MISSING_EVIDENCE_SCOPE, candidate.missing)
            self.assertIn(query.MISSING_SGD_EVIDENCE, candidate.missing)

    def test_query_accepts_resolved_context_equivalently(self):
        resolution = query.resolve_context(self.yeast, self.catalog, registry=REGISTRY)
        from_resolution = query.query_candidates(resolution, self.catalog)
        from_spec = query.query_candidates(self.yeast, self.catalog, registry=REGISTRY)
        self.assertEqual(from_resolution.to_dict(), from_spec.to_dict())
        self.assertEqual(from_resolution.digest, from_spec.digest)

    def test_query_rejects_superclass_flag_with_resolution(self):
        resolution = query.resolve_context(self.yeast, self.catalog, registry=REGISTRY)
        _expect_contract_error(
            query.query_candidates,
            resolution,
            self.catalog,
            include_subclasses=True,
        )


class HumanQueryTests(_CatalogCase):
    def test_human_candidates_are_e0_with_explicit_missing(self):
        response = self.query(self.human)
        self.assertEqual(response.context_status, context_module.STATUS_VALID)
        self.assertEqual(response.taxon_id, catalog_module.HUMAN_TAXON_ID)
        self.assertEqual(
            response.candidate_ids,
            ("R-SYN-1001", "R-SYN-1002", "R-SYN-1003", "R-SYN-1004"),
        )
        for candidate in response.candidates:
            self.assertEqual(candidate.grade, "E0")
            self.assertEqual(candidate.evidence, ())
            self.assertEqual(candidate.conflicts, ())
            self.assertIn(query.MISSING_HUMAN_EVIDENCE, candidate.missing)
            self.assertIn(query.MISSING_HUMAN_BULK_EVIDENCE, candidate.missing)
        self.assertEqual(dict(response.readiness), EXPECTED_READINESS)

    def test_human_schema_only_returns_no_candidates(self):
        schema = make_spec(
            taxon_id=catalog_module.HUMAN_TAXON_ID,
            cell_class=CELL_SCHEMA,
            anatomy=None,
            evidence_scope=query.EVIDENCE_CATALOG_ONLY,
        )
        response = self.query(schema)
        self.assertEqual(response.context_status, context_module.STATUS_SCHEMA_ONLY)
        self.assertEqual(response.candidates, ())
        self.assertEqual(response.candidate_count, 0)
        self.assertIn(query.MISSING_SPECIFIC_CL, response.context_missing)
        self.assertEqual(response.missing, (query.MISSING_SPECIFIC_CL,))
        self.assertEqual(response.refusal_reasons, ())
        self.assertEqual(dict(response.readiness), CLOSED_READINESS)

    def test_human_evidence_request_refused_without_candidates(self):
        response = self.query(human_spec(evidence_scope=query.EVIDENCE_SGD))
        self.assertEqual(response.context_status, context_module.STATUS_REFUSED)
        self.assertEqual(response.candidates, ())
        self.assertEqual(
            response.refusal_reasons,
            (context_module.REFUSAL_HUMAN_EVIDENCE_UNSUPPORTED,),
        )
        self.assertEqual(dict(response.readiness), CLOSED_READINESS)
        self.assertEqual(
            [dict(item)["code"] for item in response.refusals],
            [context_module.REFUSAL_HUMAN_EVIDENCE_UNSUPPORTED],
        )
        self.assertIs(response.executable, False)
        self.assertIs(response.evidence_admitted, False)
        self.assertIs(response.numeric_entry_allowed, False)

    def test_cross_species_refusal_reaches_the_candidate_set(self):
        resolutions = query.resolve_context_batch(
            [self.yeast, self.human], self.catalog, registry=REGISTRY
        )
        response = query.query_candidates(resolutions[0], self.catalog)
        self.assertEqual(response.context_status, context_module.STATUS_REFUSED)
        self.assertEqual(
            response.refusal_reasons,
            (context_module.REFUSAL_CROSS_SPECIES_CONTEXT,),
        )
        self.assertEqual(response.candidates, ())
        self.assertEqual(dict(response.readiness), CLOSED_READINESS)

    def test_taxonomy_anatomy_refusals_reach_the_candidate_set(self):
        mismatched = make_spec(cell_class=CELL_HUMAN)
        response = self.query(mismatched)
        self.assertEqual(response.context_status, context_module.STATUS_REFUSED)
        self.assertIn(
            context_module.REFUSAL_CONTEXT_TAXON_MISMATCH, response.refusal_reasons
        )
        anatomy = self.query(make_spec(anatomy=TISSUE_HUMAN))
        self.assertIn(
            context_module.REFUSAL_ANATOMY_TAXON_MISMATCH, anatomy.refusal_reasons
        )
        self.assertEqual(anatomy.candidates, ())


class SuperclassExpansionTests(_CatalogCase):
    def test_fungal_superclass_expands_to_yeast_cell(self):
        response = self.query(
            make_spec(cell_class=CELL_FUNGAL), include_subclasses=True
        )
        self.assertEqual(response.context_status, context_module.STATUS_VALID)
        self.assertTrue(response.matched_via_superclass)
        self.assertEqual(
            response.expanded_cell_class_ids, (context_module.YEAST_CELL_SCOPE,)
        )
        self.assertTrue(all(item.matched_via_superclass for item in response.candidates))
        matches = [dict(item) for item in response.superclass_matches]
        self.assertFalse(matches[0]["matched_via_superclass"])
        self.assertEqual(matches[0]["term_id"], context_module.FUNGAL_CELL_SCOPE)
        self.assertTrue(all(item["matched_via_superclass"] for item in matches[1:]))
        self.assertTrue(all(item["executable"] is False for item in matches))
        self.assertEqual(dict(response.readiness), EXPECTED_READINESS)
        self.assertEqual(response.refusal_reasons, ())

    def test_superclass_expansion_does_not_inherit_evidence_or_gates(self):
        plain = self.query(make_spec(cell_class=CELL_FUNGAL))
        expanded = self.query(
            make_spec(cell_class=CELL_FUNGAL), include_subclasses=True
        )
        self.assertEqual(plain.candidate_ids, expanded.candidate_ids)
        for left, right in zip(plain.candidates, expanded.candidates):
            self.assertEqual(left.grade, right.grade)
            self.assertEqual(left.evidence, right.evidence)
            self.assertEqual(left.conflicts, right.conflicts)
            self.assertEqual(left.missing, right.missing)
            self.assertIs(right.matched_via_superclass, True)
        self.assertFalse(plain.matched_via_superclass)
        self.assertEqual(dict(expanded.readiness), dict(plain.readiness))

    def test_leaf_yeast_cell_has_no_expansion(self):
        response = self.query(include_subclasses=True)
        self.assertFalse(response.matched_via_superclass)
        self.assertEqual(response.expanded_cell_class_ids, ())
        # Stage L-3 still records the requested term (flag false) but adds no
        # expanded term, so nothing is inherited through a hierarchy edge.
        self.assertEqual(len(response.superclass_matches), 1)
        only = dict(response.superclass_matches[0])
        self.assertEqual(only["term_id"], context_module.YEAST_CELL_SCOPE)
        self.assertIs(only["matched_via_superclass"], False)
        self.assertIs(only["executable"], False)
        self.assertFalse(any(item.matched_via_superclass for item in response.candidates))

    def test_query_spec_and_expansion_flags_are_explicit(self):
        expanded = query.query_candidates(
            make_spec(cell_class=CELL_FUNGAL),
            self.catalog,
            registry=REGISTRY,
            include_subclasses=True,
        )
        self.assertTrue(expanded.matched_via_superclass)
        self.assertEqual(
            expanded.to_dict()["matched_via_superclass"], True
        )
        self.assertEqual(
            expanded.to_dict()["expanded_cell_class_ids"],
            [context_module.YEAST_CELL_SCOPE],
        )


# ---------------------------------------------------------------------------
# Candidate explanation


class ExplanationTests(_CatalogCase):
    def setUp(self) -> None:
        self.response = self.query()
        self.by_id = {candidate.pathway_id: candidate for candidate in self.response.candidates}

    def test_explanation_shows_exact_pinned_evidence(self):
        explanation = query.explain_candidate("R-SYN-2001", self.response)
        self.assertEqual(explanation.schema, query.EXPLANATION_SCHEMA)
        self.assertEqual(explanation.pathway_id, "R-SYN-2001")
        self.assertEqual(explanation.grade, "E2")
        self.assertEqual(explanation.mapping_methods, ("gene_entity_membership",))
        self.assertEqual([item["evidence_id"] for item in explanation.evidence], ["E-SYN-2"])
        self.assertEqual(
            [item["status"] for item in explanation.evidence], ["accepted"]
        )
        self.assertEqual([item["accession"] for item in explanation.evidence], ["S0000002"])
        self.assertEqual(explanation.conflicts, ())
        catalog_rows = self.catalog.pathway_evidence("R-SYN-2001")
        self.assertEqual(
            [item["evidence_id"] for item in explanation.evidence],
            [row["evidence_id"] for row in catalog_rows],
        )
        self.assertEqual(dict(explanation.readiness), EXPECTED_READINESS)
        self.assertFalse(explanation.executable)
        self.assertFalse(explanation.evidence_admitted)
        self.assertFalse(explanation.numeric_entry_allowed)
        self.assertIs(explanation.structure_only, True)
        self.assertIs(explanation.to_dict()["no_fabricated_evidence"], True)

    def test_explanation_hierarchy_children_and_path(self):
        top = self.response.explain_candidate("R-SYN-2001")
        top_payload = top.to_dict()
        self.assertEqual(top_payload["hierarchy"]["path"], ["R-SYN-2001"])
        self.assertEqual(top_payload["hierarchy"]["ancestors"], [])
        self.assertEqual(
            top_payload["hierarchy"]["children"], ["R-SYN-2002", "R-SYN-2003"]
        )
        child = self.response.explain_candidate("R-SYN-2002")
        child_payload = child.to_dict()
        self.assertEqual(
            child_payload["hierarchy"]["path"], ["R-SYN-2001", "R-SYN-2002"]
        )
        self.assertEqual(
            child_payload["hierarchy"]["ancestors"][0]["name"],
            "Synthetic yeast pathway root B",
        )

    def test_explanation_keeps_refused_and_conflicted_rows(self):
        explanation = self.response.explain_candidate("R-SYN-2002")
        self.assertEqual(explanation.grade, "E1")
        self.assertEqual(explanation.conflicts, ("E-SYN-4",))
        self.assertEqual(
            [item["evidence_id"] for item in explanation.evidence],
            ["E-SYN-1", "E-SYN-3", "E-SYN-4"],
        )
        self.assertEqual(
            {item["evidence_id"]: item["status"] for item in explanation.evidence},
            {"E-SYN-1": "accepted", "E-SYN-3": "rejected", "E-SYN-4": "conflicted"},
        )
        self.assertEqual(explanation.evidence[1]["conflict_group"], "CG-SYN-1")
        self.assertIn("gene_entity_membership", explanation.mapping_methods)

    def test_explanation_license_and_source(self):
        explanation = self.response.explain_candidate("R-SYN-2002")
        payload = explanation.to_dict()
        source = payload["source"]
        self.assertEqual(source["catalog_content_digest"], self.catalog.content_digest)
        self.assertEqual(source["catalog_release"], self.catalog.reactome_release)
        self.assertEqual(source["catalog_database_filename"], "catalog.sqlite")
        self.assertEqual(source["evidence_index"], query.EVIDENCE_INDEX_CATALOG)
        license_payload = payload["license"]
        self.assertEqual(license_payload["status"], "verified")
        self.assertEqual(license_payload["license_ids"], ["CC0-1.0"])

    def test_explanation_never_fabricates_evidence_rows(self):
        explanation = self.response.explain_candidate("R-SYN-2002")
        rows = {
            row["evidence_id"]: row
            for row in self.catalog.pathway_evidence("R-SYN-2002")
        }
        for item in explanation.evidence:
            self.assertIn(item["evidence_id"], rows)
            expected = rows[item["evidence_id"]]
            self.assertEqual(item["source"], expected["source"])
            self.assertEqual(item["accession"], expected["accession"])
            self.assertEqual(item["grade"], expected["grade"])
            self.assertEqual(item["citation"], expected["citation"])
            self.assertEqual(item["conditions"], expected["conditions_json"])
            self.assertEqual(item["conflict_group"], expected["conflict_group"])
            self.assertEqual(item["method"], expected["method"])
            self.assertEqual(item["status"], expected["status"])
        self.assertEqual(
            set(explanation.conflicts),
            {
                row["evidence_id"]
                for row in self.catalog.pathway_evidence("R-SYN-2002")
                if row["status"] == "conflicted"
            },
        )

    def test_explanation_is_deterministic_and_json_safe(self):
        first = query.explain_candidate("R-SYN-2002", self.response)
        second = self.response.explain_candidate("R-SYN-2002")
        self.assertEqual(first.to_dict(), second.to_dict())
        _json_safe(first.to_dict())
        self.assertEqual(len(first.digest), 64)
        self.assertEqual(first.to_dict()["digest"], first.digest)

    def test_unknown_candidate_is_refused(self):
        _expect_contract_error(self.response.explain_candidate, "R-SYN-9999")
        _expect_contract_error(query.explain_candidate, "R-SYN-9999", self.response)
        _expect_contract_error(query.explain_candidate, "R-SYN-2001", "not-a-set")

    def test_schema_only_context_cannot_explain_a_candidate(self):
        schema = make_spec(
            taxon_id=catalog_module.HUMAN_TAXON_ID,
            cell_class=CELL_SCHEMA,
            anatomy=None,
            evidence_scope=query.EVIDENCE_CATALOG_ONLY,
        )
        response = self.query(schema)
        _expect_contract_error(query.explain_candidate, "R-SYN-1001", response)


# ---------------------------------------------------------------------------
# Optional Stage L-4 evidence-index adapter


class EvidenceIndexAdapterTests(_CatalogCase):
    def _catalog_index(self) -> dict[str, list[dict[str, object]]]:
        return {
            pathway_id: [dict(row) for row in self.catalog.pathway_evidence(pathway_id)]
            for pathway_id in ("R-SYN-2001", "R-SYN-2002", "R-SYN-2003")
        }

    def test_supplied_index_replaces_grades_without_importing_l4(self):
        index = self._catalog_index()
        for records in index.values():
            for record in records:
                if record["evidence_id"] == "E-SYN-2":
                    record["status"] = "rejected"
        response = query.query_candidates(
            self.yeast, self.catalog, registry=REGISTRY, evidence_index=index
        )
        self.assertEqual(response.evidence_index, query.EVIDENCE_INDEX_SUPPLIED)
        by_id = {candidate.pathway_id: candidate for candidate in response.candidates}
        self.assertEqual(by_id["R-SYN-2001"].grade, "E0")
        self.assertEqual(by_id["R-SYN-2001"].evidence, ())
        self.assertEqual(by_id["R-SYN-2002"].grade, "E1")

    def test_adapter_accepts_mapping_by_pathway_and_method_objects(self):
        index = self._catalog_index()

        class ByPathway:
            by_pathway = index

        class ByMethod:
            def pathway_evidence(self, pathway_id):
                return index[pathway_id]

        responses = [
            query.query_candidates(
                self.yeast, self.catalog, registry=REGISTRY, evidence_index=source
            )
            for source in (index, ByPathway(), ByMethod())
        ]
        self.assertEqual(len({response.digest for response in responses}), 1)
        self.assertEqual(
            {response.evidence_index for response in responses},
            {query.EVIDENCE_INDEX_SUPPLIED},
        )

    def test_adapter_accepts_stage_l4_evidence_index_records(self):
        """Duck-type the concurrent L-4 ``EvidenceIndex.records`` shape."""

        class Link:
            def __init__(self, pathway_st_id, method, confidence, status):
                self.pathway_st_id = pathway_st_id
                self.method = method
                self.confidence = confidence
                self.status = status

        class Record:
            def __init__(self, row, pathway_st_id):
                self.evidence_id = row["evidence_id"]
                self.source = row["source"]
                self.accession = row["accession"]
                self.grade = row["grade"]
                self.citation = row["citation"]
                self.conditions_json = row["conditions_json"]
                self.conflict_group = row["conflict_group"]
                self.pathway_links = (
                    Link(pathway_st_id, row["method"], row["confidence"], row["status"]),
                )

        class EvidenceIndex:
            def __init__(self, records):
                self.records = tuple(records)

        index = self._catalog_index()
        records = [
            Record(row, pathway_id)
            for pathway_id, rows in index.items()
            for row in rows
        ]
        l4_like = EvidenceIndex(records)
        response = query.query_candidates(
            self.yeast, self.catalog, registry=REGISTRY, evidence_index=l4_like
        )
        # The records-based index only names pathways that carry a link; the
        # fixture's evidence-free pathway stays explicitly absent, matching a
        # mapping that omits the same key.
        comparable = {
            pathway_id: rows for pathway_id, rows in index.items() if rows
        }
        by_mapping = query.query_candidates(
            self.yeast, self.catalog, registry=REGISTRY, evidence_index=comparable
        )
        self.assertEqual(response.digest, by_mapping.digest)
        self.assertEqual(response.evidence_index, query.EVIDENCE_INDEX_SUPPLIED)
        by_id = {candidate.pathway_id: candidate for candidate in response.candidates}
        self.assertEqual(by_id["R-SYN-2001"].grade, "E2")
        self.assertEqual(by_id["R-SYN-2002"].conflicts, ("E-SYN-4",))

    def test_missing_index_pathway_is_explicit(self):
        index = {
            "R-SYN-2001": [],
            "R-SYN-2002": [],
            # R-SYN-2003 deliberately absent.
        }
        response = query.query_candidates(
            self.yeast, self.catalog, registry=REGISTRY, evidence_index=index
        )
        by_id = {candidate.pathway_id: candidate for candidate in response.candidates}
        self.assertIn(
            query.MISSING_SUPPLIED_INDEX, by_id["R-SYN-2003"].missing
        )
        self.assertNotIn(
            query.MISSING_SUPPLIED_INDEX, by_id["R-SYN-2001"].missing
        )

    def test_invalid_index_is_refused(self):
        _expect_contract_error(
            query.query_candidates,
            self.yeast,
            self.catalog,
            registry=REGISTRY,
            evidence_index="not-an-index",
        )
        _expect_contract_error(
            query.query_candidates,
            self.yeast,
            self.catalog,
            registry=REGISTRY,
            evidence_index={"R-SYN-2001": [{"evidence_id": "E-SYN-1"}]},
        )


# ---------------------------------------------------------------------------
# Stage H/I/K pure-data seam


class SeamTests(_CatalogCase):
    def setUp(self) -> None:
        self.structural = query.build_structural_candidate(self.catalog, "R-SYN-2002")
        self.overlay = query.build_overlay_skeleton(self.structural)
        self.admission = query.build_admission_proposal(self.overlay)

    def test_structural_candidate_is_unexecuted_structure(self):
        structural = self.structural
        self.assertEqual(structural.schema, query.STRUCTURAL_CANDIDATE_SCHEMA)
        self.assertEqual(structural.pathway_id, "R-SYN-2002")
        self.assertEqual(structural.taxon_id, catalog_module.YEAST_TAXON_ID)
        self.assertEqual(structural.source_release, "fixture-reactome-98")
        self.assertEqual(structural.event_ids, ("R-SYN-4003",))
        self.assertEqual(
            structural.entity_ids, ("NCBI:10002", "UniProt:P0SYN003")
        )
        self.assertEqual(structural.compartment_ids, ("R-SYN-C-2",))
        self.assertEqual(
            [item["pathway_id"] for item in structural.ancestors], ["R-SYN-2001"]
        )
        self.assertEqual(structural.child_ids, ())
        self.assertEqual(structural.catalog_content_digest, self.catalog.content_digest)
        self.assertIsNone(structural.context_digest)
        self.assertIs(structural.structure_only, True)
        self.assertIs(structural.executable, False)
        self.assertIs(structural.evidence_admitted, False)
        self.assertIs(structural.numeric_entry_allowed, False)
        self.assertEqual(dict(structural.readiness), EXPECTED_READINESS)
        _json_safe(structural.to_dict())

    def test_structural_candidate_context_trace(self):
        resolution = query.resolve_context(self.yeast, self.catalog, registry=REGISTRY)
        structural = query.build_structural_candidate(
            self.catalog, "R-SYN-2002", context=resolution
        )
        self.assertEqual(structural.context_digest, resolution.digest)

    def test_structural_candidate_refuses_unknown_or_cross_species(self):
        _expect_contract_error(
            query.build_structural_candidate, self.catalog, "R-SYN-9999"
        )
        human_resolution = query.resolve_context(
            self.human, self.catalog, registry=REGISTRY
        )
        with self.assertRaises(query.StageLQueryError) as caught:
            query.build_structural_candidate(
                self.catalog, "R-SYN-2002", context=human_resolution
            )
        self.assertEqual(caught.exception.code, "CONTEXT_TAXON_MISMATCH")

    def test_overlay_skeleton_missing_direction_parameters_context(self):
        overlay = self.overlay
        self.assertEqual(overlay.schema, query.OVERLAY_SKELETON_SCHEMA)
        self.assertEqual(set(overlay.missing), {"direction", "parameters", "context"})
        self.assertIs(overlay.complete, False)
        self.assertIs(overlay.overlay_ready, False)
        self.assertEqual(dict(overlay.readiness), CLOSED_READINESS)
        self.assertIs(overlay.executable, False)
        self.assertIs(overlay.evidence_admitted, False)
        self.assertIs(overlay.numeric_entry_allowed, False)
        self.assertEqual([item for item in overlay.blockers], list(query.OVERLAY_BLOCKERS))
        self.assertIs(overlay.structural, self.structural)
        _json_safe(overlay.to_dict())

    def test_admission_proposal_is_always_no_go(self):
        admission = self.admission
        self.assertEqual(admission.schema, query.ADMISSION_PROPOSAL_SCHEMA)
        self.assertEqual(admission.decision, query.ADMISSION_DECISION_NO_GO)
        self.assertEqual(admission.g4_status, query.ADMISSION_G4_NOT_PERFORMED)
        self.assertEqual(set(admission.blockers), set(query.ADMISSION_BLOCKERS))
        self.assertEqual(dict(admission.readiness), CLOSED_READINESS)
        self.assertIs(admission.executable, False)
        self.assertIs(admission.evidence_admitted, False)
        self.assertIs(admission.numeric_entry_allowed, False)
        self.assertEqual(
            dict(admission.source)["catalog_content_digest"], self.catalog.content_digest
        )
        _json_safe(admission.to_dict())

    def test_upstream_g4_go_claim_is_not_accepted(self):
        proposal = query.build_admission_proposal(
            self.structural, g4_report={"decision": "GO"}
        )
        self.assertEqual(proposal.decision, query.ADMISSION_DECISION_NO_GO)
        self.assertEqual(proposal.g4_status, "caller_claimed_go_not_admitted_by_stage_l")
        self.assertIn("g4_pass_not_asserted_by_stage_l", proposal.blockers)
        no_go = query.build_admission_proposal(self.structural, g4_report={"decision": "NO_GO"})
        self.assertEqual(no_go.decision, query.ADMISSION_DECISION_NO_GO)
        self.assertEqual(no_go.g4_status, "no_go")
        _expect_contract_error(
            query.build_admission_proposal, self.structural, g4_report={"decision": "MAYBE"}
        )

    def test_admission_proposal_cannot_be_constructed_as_go(self):
        source = {
            "pathway_id": "R-SYN-2002",
            "taxon_id": catalog_module.YEAST_TAXON_ID,
            "source_release": "fixture-reactome-98",
            "catalog_content_digest": self.catalog.content_digest,
        }
        _expect_contract_error(
            query.AdmissionProposal,
            schema=query.ADMISSION_PROPOSAL_SCHEMA,
            candidate_id="R-SYN-2002",
            source=source,
            decision=query.ADMISSION_DECISION_GO,
            g4_status="verified",
            blockers=("none",),
            readiness=CLOSED_READINESS,
        )

    def test_overlay_skeleton_rejects_missing_fields(self):
        _expect_contract_error(
            query.OverlaySkeleton,
            schema=query.OVERLAY_SKELETON_SCHEMA,
            structural=self.structural,
            missing=("direction", "parameters"),
            blockers=(),
            readiness=CLOSED_READINESS,
        )

    def test_pure_data_audit_closes_every_gate(self):
        expected_open = {
            "CandidateSet": ["catalog_query_ready"],
            "StructuralCandidate": ["catalog_query_ready"],
            "OverlaySkeleton": [],
            "AdmissionProposal": [],
        }
        for obj in (self.query(), self.structural, self.overlay, self.admission):
            audit = query.audit_pure_data(obj)
            self.assertTrue(audit["pure_data"])
            self.assertIs(audit["structure_only"], True)
            self.assertIs(audit["executable"], False)
            self.assertIs(audit["evidence_admitted"], False)
            self.assertIs(audit["numeric_entry_allowed"], False)
            self.assertIs(audit["numeric_entry_available"], False)
            self.assertEqual(
                audit["open_readiness"], expected_open[type(obj).__name__]
            )
            self.assertEqual(audit["admissible_operations"], [])
            self.assertFalse(audit["network_used"])
            self.assertFalse(audit["database_writes"])
        _expect_contract_error(query.audit_pure_data, {"not": "an object"})

    def test_numeric_entry_is_refused_before_any_call(self):
        counter = mock.Mock()
        with self.assertRaises(query.StageLExecutabilityError):
            query.refuse_numeric_entry(self.query(), counter, 1, 2, three=3)
        counter.assert_not_called()
        with self.assertRaises(query.StageLExecutabilityError):
            query.refuse_numeric_entry(self.overlay)
        _expect_contract_error(query.refuse_numeric_entry, self.overlay, "not-callable")

    def test_seam_digests_are_deterministic(self):
        second = query.build_structural_candidate(self.catalog, "R-SYN-2002")
        overlay = query.build_overlay_skeleton(second)
        admission = query.build_admission_proposal(overlay)
        self.assertEqual(self.structural.digest, second.digest)
        self.assertEqual(self.overlay.digest, overlay.digest)
        self.assertEqual(self.admission.digest, admission.digest)
        self.assertEqual(
            {len(self.structural.digest), len(self.overlay.digest), len(self.admission.digest)},
            {64},
        )


# ---------------------------------------------------------------------------
# Determinism, no network, no writes and no numeric calls


class IsolationTests(_CatalogCase):
    def test_query_and_explanation_are_deterministic(self):
        first = self.query()
        second = self.query()
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(
            first.explain_candidate("R-SYN-2002").to_dict(),
            second.explain_candidate("R-SYN-2002").to_dict(),
        )

    def test_reopening_the_catalog_yields_the_same_response(self):
        with catalog_module.Catalog.open(CATALOG_DB) as reopened:
            response = query.query_candidates(self.yeast, reopened, registry=REGISTRY)
        self.assertEqual(response.to_dict(), self.query().to_dict())

    def test_database_bytes_are_not_written(self):
        before = catalog_module.sha256_file(CATALOG_DB)
        self.query()
        self.query(self.human)
        self.query(include_subclasses=True)
        structural = query.build_structural_candidate(self.catalog, "R-SYN-2002")
        query.build_admission_proposal(query.build_overlay_skeleton(structural))
        self.assertEqual(catalog_module.sha256_file(CATALOG_DB), before)

    def test_no_new_database_connection_is_opened(self):
        with mock.patch(
            "sqlite3.connect",
            side_effect=AssertionError("Stage L queries must use the opened read-only catalog"),
        ):
            self.query()
            structural = query.build_structural_candidate(self.catalog, "R-SYN-2002")
            query.build_admission_proposal(query.build_overlay_skeleton(structural))

    def test_no_network_socket_is_opened(self):
        with mock.patch(
            "socket.socket", side_effect=AssertionError("Stage L must stay offline")
        ):
            self.query()
            self.query(self.human)

    def test_module_imports_are_network_and_numeric_free(self):
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported.add(node.module)
        self.assertEqual(imported & NETWORK_MODULES, set())
        self.assertEqual(imported & NUMERIC_MODULES, set())
        source = MODULE_PATH.read_text(encoding="utf-8")
        for forbidden in ("sqlite3", "socket", "requests", "urllib", "numpy", "scipy"):
            self.assertNotIn(f"import {forbidden}", source)
            self.assertNotIn(f"from {forbidden}", source)

    def test_numeric_entry_counters_stay_zero(self):
        counters = {"calls": 0}

        def _numeric_spy(*args, **kwargs):
            counters["calls"] += 1
            raise AssertionError("Stage L must never reach a numeric entry point")

        with mock.patch(
            "cytoweave.stage_j_gate.numeric_entry", side_effect=_numeric_spy
        ), mock.patch(
            "cytoweave.stage_k_gate.numeric_entry", side_effect=_numeric_spy
        ):
            response = self.query()
            self.query(self.human)
            explanation = response.explain_candidate("R-SYN-2002")
            structural = query.build_structural_candidate(self.catalog, "R-SYN-2002")
            overlay = query.build_overlay_skeleton(structural)
            query.build_admission_proposal(overlay)
            query.audit_pure_data(response)
            query.audit_pure_data(overlay)
            self.assertEqual(explanation.grade, "E1")
        self.assertEqual(counters["calls"], 0)

    def test_readiness_constant_matches_design_and_catalog(self):
        self.assertEqual(query.READINESS, EXPECTED_READINESS)
        self.assertEqual(query.CLOSED_READINESS, CLOSED_READINESS)
        self.assertEqual(
            set(query.READINESS), set(context_module.READINESS_KEYS)
        )
        self.assertEqual(dict(query.READINESS), dict(catalog_module.READINESS))
        self.assertEqual(
            set(query.STRUCTURE_ONLY_FLAGS),
            {"structure_only", "executable", "evidence_admitted", "numeric_entry_allowed"},
        )
        for key in ("executable", "evidence_admitted", "numeric_entry_allowed"):
            self.assertIs(query.STRUCTURE_ONLY_FLAGS[key], False)
        self.assertIs(query.STRUCTURE_ONLY_FLAGS["structure_only"], True)


# ---------------------------------------------------------------------------
# Offline CLI


class CliTests(unittest.TestCase):
    def _run(self, argv) -> tuple[int, dict]:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = query.main(argv)
        return code, json.loads(buffer.getvalue())

    def test_check_fixture_command(self):
        code, report = self._run(["check", "--offline", "--fixture"])
        self.assertEqual(code, query.EXIT_OK)
        self.assertTrue(report["ok"])
        self.assertFalse(report["network_used"])
        flat_code, flat_report = self._run(["--check", "--offline", "--fixture"])
        self.assertEqual(flat_code, query.EXIT_OK)
        self.assertEqual(flat_report, report)

    def test_check_tampered_fixture_exit_code(self):
        with temporary_query_fixture() as target:
            path = target / query.FIXTURE_EXPECTATIONS_FILE
            path.write_bytes(path.read_bytes() + b"\n")
            code, report = self._run(["check", "--fixture", "--fixture-dir", str(target)])
        self.assertEqual(code, query.EXIT_MISMATCH)
        self.assertFalse(report["ok"])

    def test_candidates_command(self):
        code, document = self._run(["candidates", "--taxon-id", "4932"])
        self.assertEqual(code, query.EXIT_OK)
        self.assertTrue(document["ok"])
        self.assertFalse(document["network_used"])
        response = document["response"]
        self.assertEqual(response["candidate_count"], 3)
        self.assertEqual(response["readiness"], EXPECTED_READINESS)
        self.assertFalse(response["executable"])
        self.assertFalse(response["evidence_admitted"])
        self.assertFalse(response["numeric_entry_allowed"])
        human_code, human = self._run(
            ["candidates", "--taxon-id", "9606", "--cell-class", "CL:9000001"]
        )
        self.assertEqual(human_code, query.EXIT_OK)
        self.assertTrue(all(item["grade"] == "E0" for item in human["response"]["candidates"]))

    def test_explain_command(self):
        code, document = self._run(
            ["explain", "--pathway-id", "R-SYN-2002", "--taxon-id", "4932"]
        )
        self.assertEqual(code, query.EXIT_OK)
        explanation = document["explanation"]
        self.assertEqual(explanation["pathway_id"], "R-SYN-2002")
        self.assertEqual(explanation["grade"], "E1")
        self.assertEqual(explanation["conflicts"], ["E-SYN-4"])
        self.assertEqual(explanation["hierarchy"]["path"], ["R-SYN-2001", "R-SYN-2002"])

    def test_seam_command(self):
        code, document = self._run(
            ["seam", "--pathway-id", "R-SYN-2002", "--taxon-id", "4932"]
        )
        self.assertEqual(code, query.EXIT_OK)
        self.assertEqual(
            set(document["overlay"]["missing"]), {"direction", "parameters", "context"}
        )
        self.assertEqual(document["admission"]["decision"], "NO_GO")
        self.assertEqual(document["audit"]["open_readiness"], [])

    def test_invalid_catalog_path_exit_code(self):
        code, report = self._run(
            [
                "candidates",
                "--taxon-id",
                "4932",
                "--catalog",
                str(ROOT / "tests" / "fixtures" / "missing.sqlite"),
            ]
        )
        self.assertEqual(code, query.EXIT_REFUSED)
        self.assertFalse(report["ok"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
