"""Stage L-3 cell context and superclass registry tests.

The tests pin the guarantees of the Stage L-3 ontology projection and the
``CellContextSpec`` validation rules (design
``docs/design/stage-l-pathway-catalog-and-cell-superclasses.md`` §2.3, §5, §6,
§9):

* exactly two species are admitted (9606, 4932) and a mixed-species batch is
  refused as ``CROSS_SPECIES_CONTEXT``;
* a yeast context requires the pilot fungal/yeast scope and the human context is
  a schema skeleton unless a specific CL cell type is selected;
* CL (cell type), CLO (cell line) and Uberon (anatomy) keep their distinct
  semantics: Uberon never fills the cell-class slot and a cell type paired with
  a cell line is ``AMBIGUOUS_CELL_CONTEXT``;
* taxon/ontology compatibility, explicit ontology version pins, anatomy
  applicability and human evidence requests are refused with machine-readable
  codes;
* an unknown ontology term is explicitly ``unresolved`` and never fabricates an
  accession; the frozen projection is authoritative, so a caller cannot relabel
  a term or widen its taxon scope;
* superclass queries only widen retrieval, every expanded term carries
  ``matched_via_superclass=true``, and no readiness flag, evidence or
  executability is inherited;
* everything is deterministic, content-addressed, offline and free of local
  paths.

The committed fixture is self-authored and synthetic; negative loader cases
rebuild an isolated temporary fixture and never modify the committed bytes.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import re
import socket
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest import mock

from cytoweave.errors import ContractError, FrozenMap
from cytoweave.specs import canonical_json

import cytoweave.stage_l_context as context


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_l_context"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_l_context.py"

REGISTRY = context.load_registry(FIXTURES)
ALL_VERSIONS = dict(REGISTRY.versions)
SHA256_TEXT = re.compile(r"^[0-9a-f]{64}$")

#: Pinned digests of the committed self-authored CC0 ontology fixture.  A change
#: here means the fixture was regenerated deliberately.
PINNED_FIXTURE_DIGESTS = {
    "README.md": "1d7a63ca00b45ae1d3c0729080c2c599c8c7b892c62c33057c918aa8bbeb4391",
    "manifest.json": "e6e8f48045947a5b581a3f9dc1d24d784915856a46272f3c389e44e3f4282dd2",
    "terms.json": "419992d480c0df8aace5dab23f268b727896737c7d7951e9248dbe67af745c01",
}

#: Modules a pure offline context registry must never import.
NETWORK_MODULES = frozenset(
    {"socket", "ssl", "http", "urllib", "ftplib", "requests", "aiohttp", "httpx", "asyncio"}
)
DATABASE_MODULES = frozenset({"sqlite3", "sqlalchemy", "psycopg", "psycopg2", "asyncpg", "pymysql"})
CLOCK_MODULES = frozenset({"time", "random", "uuid", "datetime", "secrets"})


# ---------------------------------------------------------------------------
# Helpers


def term(ontology: str, term_id: str) -> context.OntologyTerm:
    resolved = REGISTRY.lookup(ontology, term_id)
    assert resolved is not None
    return resolved


CELL_YEAST = term(context.ONTOLOGY_INTERNAL, context.YEAST_CELL_SCOPE)
CELL_FUNGAL = term(context.ONTOLOGY_INTERNAL, context.FUNGAL_CELL_SCOPE)
CELL_GENERIC = term(context.ONTOLOGY_INTERNAL, context.GENERIC_EUKARYOTIC_SCOPE)
CELL_HUMAN = term(context.ONTOLOGY_CL, "CL:9000001")
CELL_SCHEMA = term(context.ONTOLOGY_CL, context.CL_SCHEMA_PLACEHOLDER)
LINE_HUMAN = term(context.ONTOLOGY_CLO, "CLO:9000001")
TISSUE_HUMAN = term(context.ONTOLOGY_UBERON, "UBERON:9000001")
TISSUE_NON_HUMAN = term(context.ONTOLOGY_UBERON, "UBERON:9000002")


def make_spec(**overrides) -> context.CellContextSpec:
    payload = {
        "taxon_id": context.YEAST_TAXON_ID,
        "cell_class": CELL_YEAST,
        "anatomy": None,
        "strain_or_line": None,
        "evidence_scope": context.EVIDENCE_SGD,
        "ontology_versions": dict(ALL_VERSIONS),
    }
    payload.update(overrides)
    return context.CellContextSpec(**payload)


def human_spec(**overrides) -> context.CellContextSpec:
    payload = {
        "taxon_id": context.HUMAN_TAXON_ID,
        "cell_class": CELL_HUMAN,
        "anatomy": TISSUE_HUMAN,
        "strain_or_line": None,
        "evidence_scope": context.EVIDENCE_CATALOG_ONLY,
        "ontology_versions": dict(ALL_VERSIONS),
    }
    payload.update(overrides)
    return context.CellContextSpec(**payload)


def resolve(spec: context.CellContextSpec, **kwargs) -> context.ContextResolution:
    return context.resolve_context(spec, REGISTRY, **kwargs)


def codes(resolution: context.ContextResolution) -> tuple[str, ...]:
    return resolution.refusal_codes


def registry_kwargs(**overrides):
    payload = {
        "schema": context.ONTOLOGY_PROJECTION_SCHEMA,
        "fixture_id": result_fixture_id(),
        "fixture_version": context.FIXTURE_VERSION,
        "sources": REGISTRY.sources,
        "terms": REGISTRY.terms,
        "file_digests": dict(REGISTRY.file_digests),
        "base_dir": FIXTURES,
    }
    payload.update(overrides)
    return payload


def result_fixture_id() -> str:
    return REGISTRY.fixture_id


def _write_tmp_fixture(tmp: Path, terms=None) -> Path:
    base = tmp / "stage_l_context"
    context.write_fixture(base, terms=terms)
    return base


def _rewrite_manifest(base: Path, mutate) -> None:
    path = base / context.FIXTURE_MANIFEST_FILE
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _expect_contract_error(callable_, *args, **kwargs) -> ContractError:
    try:
        callable_(*args, **kwargs)
    except ContractError as exc:
        return exc
    raise AssertionError("expected a ContractError")


# ---------------------------------------------------------------------------
# Fixture integrity and loader strictness


class FixtureIntegrityTests(unittest.TestCase):
    def test_committed_fixture_matches_rebuilt_bytes(self):
        report = context.check_fixture(FIXTURES)
        self.assertTrue(report["ok"], report["differences"])
        self.assertEqual(report["fixture_id"], context.FIXTURE_ID)
        self.assertEqual(report["differences"], [])

    def test_pinned_digests(self):
        self.assertEqual(context.fixture_digests(FIXTURES), PINNED_FIXTURE_DIGESTS)

    def test_fixture_payload_rebuild_is_deterministic(self):
        first = context.build_fixture_payload()
        second = context.build_fixture_payload()
        self.assertEqual(first, second)
        self.assertEqual(
            first["terms.json"], context.build_fixture_payload(REGISTRY.terms)["terms.json"]
        )

    def test_fixture_is_small_and_synthetic(self):
        total = sum(len(raw) for raw in context.build_fixture_payload().values())
        self.assertLessEqual(total, 16_384)
        self.assertEqual(len(REGISTRY.terms), 10)
        manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
        self.assertFalse(manifest["real_ontology_export"])
        self.assertEqual(manifest["data_provenance"], "self_authored_synthetic")
        for name, expected in context.FIXTURE_CLAIMS.items():
            self.assertIs(manifest["claims"][name], expected)
        for raw in context.build_fixture_payload().values():
            text = raw.decode("utf-8")
            self.assertNotIn("http://", text)
            self.assertNotIn("https://", text)

    def test_manifest_pins_every_ontology_metadata(self):
        self.assertEqual(
            tuple(source.ontology for source in REGISTRY.sources),
            context.ONTOLOGY_ORDER,
        )
        for source in REGISTRY.sources:
            self.assertTrue(source.version.strip())
            self.assertEqual(source.license_id, context.FIXTURE_LICENSE_ID)
            self.assertTrue(source.attribution.strip())
            self.assertEqual(source.provenance, "synthetic_fixture")
            self.assertRegex(source.terms_sha256, SHA256_TEXT)
            self.assertEqual(
                source.term_count,
                sum(1 for item in REGISTRY.terms if item.ontology == source.ontology),
            )
        self.assertEqual(dict(REGISTRY.license_ids)["CL"], context.FIXTURE_LICENSE_ID)

    def test_terms_have_stable_ids_labels_and_parents(self):
        self.assertEqual(REGISTRY.terms, tuple(sorted(REGISTRY.terms, key=context._term_order_key)))
        self.assertEqual(len({item.term_id for item in REGISTRY.terms}), len(REGISTRY.terms))
        for item in REGISTRY.terms:
            self.assertTrue(item.label.strip())
            self.assertIsNotNone(item.taxon_scope)
            self.assertIn(item.taxon_scope, context.ALLOWED_TAXA)
            if item.parent_id is not None:
                parent = REGISTRY.lookup(item.ontology, item.parent_id)
                self.assertIsNotNone(parent)
        self.assertEqual(len(REGISTRY.children(context.FUNGAL_CELL_SCOPE)), 1)
        self.assertEqual(
            tuple(item.term_id for item in REGISTRY.children(context.CL_SCHEMA_PLACEHOLDER)),
            ("CL:9000001", "CL:9000002"),
        )

    def test_internal_scope_terms_are_marked_unresolved(self):
        self.assertFalse(CELL_YEAST.mapped)
        self.assertTrue(CELL_HUMAN.mapped)
        resolution = resolve(make_spec())
        self.assertEqual(
            resolution.context_scope.cell_class_mapping,
            context.ONTOLOGY_MAPPING_UNRESOLVED,
        )
        human = resolve(human_spec())
        self.assertEqual(
            human.context_scope.cell_class_mapping,
            context.ONTOLOGY_MAPPING_RESOLVED,
        )

    def test_write_fixture_round_trip_is_byte_stable(self):
        with tempfile.TemporaryDirectory() as raw:
            base = _write_tmp_fixture(Path(raw))
            self.assertEqual(context.fixture_digests(base), PINNED_FIXTURE_DIGESTS)
            loaded = context.load_registry(base)
            self.assertEqual(loaded.digest, REGISTRY.digest)
            self.assertTrue(context.check_fixture(base)["ok"])

    def test_loader_rejects_tampered_terms_bytes(self):
        with tempfile.TemporaryDirectory() as raw:
            base = _write_tmp_fixture(Path(raw))
            path = base / context.FIXTURE_TERMS_FILE
            raw_bytes = bytearray(path.read_bytes())
            raw_bytes[-3] = ord(" ")
            path.write_bytes(bytes(raw_bytes))
            _expect_contract_error(context.load_registry, base)

    def test_loader_rejects_extra_member(self):
        with tempfile.TemporaryDirectory() as raw:
            base = _write_tmp_fixture(Path(raw))
            (base / "notes.txt").write_text("extra", encoding="utf-8")
            _expect_contract_error(context.load_registry, base)

    def test_loader_requires_manifest(self):
        with tempfile.TemporaryDirectory() as raw:
            base = _write_tmp_fixture(Path(raw))
            (base / context.FIXTURE_MANIFEST_FILE).unlink()
            _expect_contract_error(context.load_registry, base)

    def test_loader_rejects_missing_ontology_version(self):
        with tempfile.TemporaryDirectory() as raw:
            base = _write_tmp_fixture(Path(raw))
            _rewrite_manifest(base, lambda payload: payload["ontologies"][0].update(version=""))
            _expect_contract_error(context.load_registry, base)

    def test_loader_rejects_missing_ontology_source(self):
        with tempfile.TemporaryDirectory() as raw:
            base = _write_tmp_fixture(Path(raw))
            _rewrite_manifest(base, lambda payload: payload["ontologies"].pop())
            _expect_contract_error(context.load_registry, base)

    def test_loader_rejects_false_synthetic_claim(self):
        with tempfile.TemporaryDirectory() as raw:
            base = _write_tmp_fixture(Path(raw))
            _rewrite_manifest(base, lambda payload: payload["claims"].update(synthetic=False))
            _expect_contract_error(context.load_registry, base)

    def test_loader_rejects_tampered_file_digest(self):
        with tempfile.TemporaryDirectory() as raw:
            base = _write_tmp_fixture(Path(raw))
            _rewrite_manifest(
                base,
                lambda payload: payload["files"][0].update(sha256="0" * 64),
            )
            _expect_contract_error(context.load_registry, base)

    def test_loader_rejects_tampered_ontology_terms_digest(self):
        with tempfile.TemporaryDirectory() as raw:
            base = _write_tmp_fixture(Path(raw))
            _rewrite_manifest(
                base,
                lambda payload: payload["ontologies"][0].update(terms_sha256="0" * 64),
            )
            _expect_contract_error(context.load_registry, base)

    def test_loader_rejects_tampered_counts(self):
        with tempfile.TemporaryDirectory() as raw:
            base = _write_tmp_fixture(Path(raw))
            _rewrite_manifest(
                base,
                lambda payload: payload["counts"].update(terms=999),
            )
            _expect_contract_error(context.load_registry, base)

    def test_loader_rejects_duplicate_terms(self):
        forged = REGISTRY.terms + (CELL_HUMAN,)
        with tempfile.TemporaryDirectory() as raw:
            base = _write_tmp_fixture(Path(raw), terms=forged)
            _expect_contract_error(context.load_registry, base)

    def test_loader_rejects_dangling_parent(self):
        forged = REGISTRY.terms + (
            context.OntologyTerm(
                ontology=context.ONTOLOGY_CL,
                term_id="CL:9999999",
                label="synthetic orphan cell",
                parent_id="CL:9999998",
                taxon_scope=context.HUMAN_TAXON_ID,
            ),
        )
        with tempfile.TemporaryDirectory() as raw:
            base = _write_tmp_fixture(Path(raw), terms=forged)
            _expect_contract_error(context.load_registry, base)

    def test_loader_rejects_hierarchy_cycle(self):
        forged = REGISTRY.terms + (
            context.OntologyTerm(
                ontology=context.ONTOLOGY_INTERNAL,
                term_id="CYTOWEAVE:cycle_a",
                label="synthetic cycle a",
                parent_id="CYTOWEAVE:cycle_b",
                taxon_scope=context.YEAST_TAXON_ID,
            ),
            context.OntologyTerm(
                ontology=context.ONTOLOGY_INTERNAL,
                term_id="CYTOWEAVE:cycle_b",
                label="synthetic cycle b",
                parent_id="CYTOWEAVE:cycle_a",
                taxon_scope=context.YEAST_TAXON_ID,
            ),
        )
        with tempfile.TemporaryDirectory() as raw:
            base = _write_tmp_fixture(Path(raw), terms=forged)
            _expect_contract_error(context.load_registry, base)

    def test_registry_requires_canonical_term_order(self):
        _expect_contract_error(
            context.OntologyRegistry,
            **registry_kwargs(terms=tuple(reversed(REGISTRY.terms))),
        )

    def test_registry_requires_every_source(self):
        _expect_contract_error(
            context.OntologyRegistry,
            **registry_kwargs(sources=REGISTRY.sources[:-1]),
        )

    def test_registry_digest_is_independent_of_local_directory(self):
        with tempfile.TemporaryDirectory() as raw:
            base = _write_tmp_fixture(Path(raw))
            copied = context.load_registry(base)
            self.assertEqual(copied.digest, REGISTRY.digest)
            self.assertEqual(copied.to_dict(), REGISTRY.to_dict())


# ---------------------------------------------------------------------------
# Ontology projection semantics


class OntologyProjectionTests(unittest.TestCase):
    def test_lookup_declared_and_unknown(self):
        self.assertEqual(REGISTRY.lookup(context.ONTOLOGY_CL, "CL:9000001"), CELL_HUMAN)
        self.assertIsNone(REGISTRY.lookup(context.ONTOLOGY_CL, "CL:9999999"))
        self.assertIsNone(REGISTRY.lookup(context.ONTOLOGY_CLO, "CLO:9999999"))

    def test_lookup_rejects_bad_identifier_syntax(self):
        _expect_contract_error(REGISTRY.lookup, context.ONTOLOGY_CL, "CL:123")
        _expect_contract_error(REGISTRY.lookup, "GO", "GO:0000001")

    def test_term_lookup_by_stable_id(self):
        self.assertEqual(REGISTRY.term("CYTOWEAVE:yeast_cell"), CELL_YEAST)
        self.assertIsNone(REGISTRY.term("CYTOWEAVE:not_declared"))
        _expect_contract_error(REGISTRY.term, "not-a-term-id")

    def test_children_are_deterministic(self):
        self.assertEqual(
            tuple(item.term_id for item in REGISTRY.children("CL:0000000")),
            ("CL:9000001", "CL:9000002"),
        )
        self.assertEqual(REGISTRY.children("CL:9000001"), ())

    def test_descendants_breadth_first(self):
        self.assertEqual(
            tuple(item.term_id for item in REGISTRY.descendants("CYTOWEAVE:fungal_cell")),
            ("CYTOWEAVE:yeast_cell",),
        )
        self.assertEqual(
            tuple(item.term_id for item in REGISTRY.descendants("CL:0000000")),
            ("CL:9000001", "CL:9000002"),
        )
        self.assertEqual(REGISTRY.descendants("CL:9000002"), ())

    def test_ancestors_nearest_first(self):
        self.assertEqual(
            tuple(item.term_id for item in REGISTRY.ancestors("CYTOWEAVE:yeast_cell")),
            ("CYTOWEAVE:fungal_cell",),
        )
        self.assertEqual(REGISTRY.ancestors("CYTOWEAVE:fungal_cell"), ())

    def test_expansion_marks_every_added_term(self):
        matches = REGISTRY.expansion("CYTOWEAVE:fungal_cell")
        self.assertEqual(
            [item.term_id for item in matches],
            ["CYTOWEAVE:fungal_cell", "CYTOWEAVE:yeast_cell"],
        )
        self.assertFalse(matches[0].matched_via_superclass)
        self.assertTrue(matches[1].matched_via_superclass)
        self.assertTrue(all(item.executable is False for item in matches))

    def test_versions_and_licenses_are_explicitly_pinned(self):
        self.assertEqual(set(REGISTRY.versions), context.ONTOLOGY_NAMES)
        for name in context.ONTOLOGY_ORDER:
            self.assertTrue(REGISTRY.versions[name].strip())
            self.assertEqual(REGISTRY.license_ids[name], context.FIXTURE_LICENSE_ID)
            self.assertTrue(REGISTRY.attributions[name].strip())

    def test_registry_digest_and_serialization(self):
        self.assertRegex(REGISTRY.digest, SHA256_TEXT)
        payload = REGISTRY.to_dict()
        self.assertNotIn("base_dir", payload)
        json.dumps(payload)
        self.assertEqual(REGISTRY.digest, context.load_registry(FIXTURES).digest)
        self.assertNotIn(str(ROOT), canonical_json(payload))


# ---------------------------------------------------------------------------
# CellContextSpec strict schema


class CellContextSpecTests(unittest.TestCase):
    def _payload(self, **overrides):
        payload = {
            "schema": context.CELL_CONTEXT_SPEC_SCHEMA,
            "taxon_id": 9606,
            "cell_class": CELL_HUMAN.to_dict(),
            "anatomy": TISSUE_HUMAN.to_dict(),
            "strain_or_line": None,
            "evidence_scope": context.EVIDENCE_CATALOG_ONLY,
            "ontology_versions": dict(ALL_VERSIONS),
        }
        payload.update(overrides)
        return payload

    def test_spec_is_frozen_and_copies_versions(self):
        versions = {"CL": ALL_VERSIONS["CL"]}
        spec = context.CellContextSpec(
            taxon_id=context.HUMAN_TAXON_ID,
            cell_class=CELL_HUMAN,
            anatomy=None,
            strain_or_line=None,
            evidence_scope=context.EVIDENCE_CATALOG_ONLY,
            ontology_versions=versions,
        )
        versions["CL"] = "mutated-after-construction"
        self.assertEqual(spec.ontology_versions["CL"], ALL_VERSIONS["CL"])
        self.assertIsInstance(spec.ontology_versions, FrozenMap)
        with self.assertRaises(FrozenInstanceError):
            spec.taxon_id = 4932  # type: ignore[misc]

    def test_digest_is_deterministic_and_content_sensitive(self):
        first = make_spec()
        second = make_spec()
        self.assertEqual(first.digest, second.digest)
        self.assertNotEqual(first.digest, make_spec(taxon_id=9606).digest)
        self.assertNotEqual(first.digest, make_spec(cell_class=CELL_FUNGAL).digest)
        self.assertNotEqual(
            first.digest,
            make_spec(evidence_scope=context.EVIDENCE_CATALOG_ONLY).digest,
        )
        self.assertRegex(first.digest, SHA256_TEXT)

    def test_from_dict_round_trip(self):
        spec = human_spec(cell_class=CELL_SCHEMA)
        restored = context.CellContextSpec.from_dict(spec.to_dict())
        self.assertEqual(restored, spec)
        self.assertEqual(restored.digest, spec.digest)
        json.dumps(spec.to_dict())

    def test_from_dict_rejects_malformed_documents(self):
        _expect_contract_error(context.CellContextSpec.from_dict, {"schema": "x"})
        payload = self._payload()
        payload["unexpected"] = 1
        _expect_contract_error(context.CellContextSpec.from_dict, payload)
        payload = self._payload(schema="cytoweave.other/v1")
        _expect_contract_error(context.CellContextSpec.from_dict, payload)

    def test_rejects_unsupported_species(self):
        for taxon in (10090, 0, -1, True, "9606", 4932.0):
            with self.subTest(taxon=taxon):
                _expect_contract_error(
                    context.CellContextSpec,
                    taxon_id=taxon,
                    cell_class=CELL_HUMAN,
                    anatomy=None,
                    strain_or_line=None,
                    evidence_scope=context.EVIDENCE_CATALOG_ONLY,
                    ontology_versions=dict(ALL_VERSIONS),
                )

    def test_rejects_unknown_evidence_scope(self):
        for scope in ("fit", "execute", "SGD_EVIDENCE", ""):
            with self.subTest(scope=scope):
                _expect_contract_error(make_spec, evidence_scope=scope)

    def test_rejects_unpinned_ontology_versions_shape(self):
        _expect_contract_error(make_spec, ontology_versions=["CL"])
        _expect_contract_error(make_spec, ontology_versions={"GO": "1"})
        _expect_contract_error(make_spec, ontology_versions={"CL": ""})
        _expect_contract_error(make_spec, ontology_versions={"CL": 1})

    def test_rejects_non_term_cell_class_and_anatomy(self):
        _expect_contract_error(make_spec, cell_class={"ontology": "CL"})
        _expect_contract_error(make_spec, cell_class="CL:9000001")
        _expect_contract_error(human_spec, anatomy="UBERON:9000001")
        _expect_contract_error(human_spec, anatomy={"ontology": "UBERON"})

    def test_rejects_uberon_in_the_cell_class_slot(self):
        _expect_contract_error(
            human_spec,
            cell_class=TISSUE_HUMAN,
        )

    def test_rejects_cell_ontology_in_the_anatomy_slot(self):
        _expect_contract_error(human_spec, anatomy=CELL_HUMAN)
        _expect_contract_error(human_spec, anatomy=LINE_HUMAN)

    def test_rejects_bad_ontolgy_term_syntax(self):
        _expect_contract_error(
            context.OntologyTerm,
            ontology=context.ONTOLOGY_CL,
            term_id="CL:123",
            label="bad",
            parent_id=None,
            taxon_scope=9606,
        )
        _expect_contract_error(
            context.OntologyTerm,
            ontology=context.ONTOLOGY_CL,
            term_id="CL:abcdefg",
            label="bad",
            parent_id=None,
            taxon_scope=9606,
        )
        _expect_contract_error(
            context.OntologyTerm,
            ontology=context.ONTOLOGY_INTERNAL,
            term_id="CYTOWEAVE:Bad",
            label="bad",
            parent_id=None,
            taxon_scope=4932,
        )

    def test_rejects_unknown_ontology(self):
        _expect_contract_error(
            context.OntologyTerm,
            ontology="GO",
            term_id="GO:0000001",
            label="bad",
            parent_id=None,
            taxon_scope=9606,
        )

    def test_rejects_unsupported_term_taxon(self):
        _expect_contract_error(
            context.OntologyTerm,
            ontology=context.ONTOLOGY_CL,
            term_id="CL:9000001",
            label="bad",
            parent_id=None,
            taxon_scope=10090,
        )

    def test_generic_terms_may_leave_the_taxon_unscoped(self):
        generic = context.OntologyTerm(
            ontology=context.ONTOLOGY_UBERON,
            term_id="UBERON:9000003",
            label="pan-species anatomical term",
            parent_id=None,
            taxon_scope=None,
        )
        self.assertIsNone(generic.taxon_scope)

    def test_rejects_parent_from_another_ontology(self):
        _expect_contract_error(
            context.OntologyTerm,
            ontology=context.ONTOLOGY_CL,
            term_id="CL:9000001",
            label="bad parent",
            parent_id="CLO:9000001",
            taxon_scope=9606,
        )

    def test_rejects_nul_labels(self):
        _expect_contract_error(
            context.OntologyTerm,
            ontology=context.ONTOLOGY_CL,
            term_id="CL:9000001",
            label="bad\x00label",
            parent_id=None,
            taxon_scope=9606,
        )

    def test_referenced_ontologies_are_canonical(self):
        self.assertEqual(
            human_spec().referenced_ontologies,
            (context.ONTOLOGY_CL, context.ONTOLOGY_UBERON),
        )
        self.assertEqual(make_spec().referenced_ontologies, (context.ONTOLOGY_INTERNAL,))


# ---------------------------------------------------------------------------
# Valid contexts


class ValidContextResolutionTests(unittest.TestCase):
    def test_valid_yeast_catalog_context(self):
        resolution = resolve(make_spec(evidence_scope=context.EVIDENCE_CATALOG_ONLY))
        self.assertEqual(resolution.status, context.STATUS_VALID)
        self.assertEqual(resolution.refusal_codes, ())
        self.assertEqual(resolution.evidence_scope, context.EVIDENCE_CATALOG_ONLY)
        self.assertEqual(resolution.context_scope.taxon_id, 4932)
        self.assertEqual(resolution.context_scope.cell_class, context.YEAST_CELL_SCOPE)
        self.assertEqual(
            resolution.context_scope.cell_class_ontology, context.ONTOLOGY_INTERNAL
        )
        self.assertIsNone(resolution.context_scope.anatomy)
        self.assertFalse(resolution.context_scope.schema_only)
        self.assertFalse(resolution.context_scope.matched_via_superclass)
        self.assertEqual(resolution.superclass_matches, ())

    def test_valid_yeast_evidence_context(self):
        resolution = resolve(make_spec())
        self.assertEqual(resolution.status, context.STATUS_VALID)
        self.assertEqual(resolution.evidence_scope, context.EVIDENCE_SGD)
        self.assertFalse(resolution.evidence_admitted)
        self.assertFalse(resolution.executable)

    def test_valid_yeast_fungal_superclass_scope(self):
        resolution = resolve(make_spec(cell_class=CELL_FUNGAL))
        self.assertEqual(resolution.status, context.STATUS_VALID)
        self.assertEqual(resolution.context_scope.cell_class, context.FUNGAL_CELL_SCOPE)

    def test_valid_human_catalog_context(self):
        resolution = resolve(human_spec())
        self.assertEqual(resolution.status, context.STATUS_VALID)
        self.assertEqual(resolution.refusal_codes, ())
        scope = resolution.context_scope
        self.assertEqual(scope.taxon_id, 9606)
        self.assertEqual(scope.cell_class, "CL:9000001")
        self.assertEqual(scope.cell_class_mapping, context.ONTOLOGY_MAPPING_RESOLVED)
        self.assertEqual(scope.anatomy, "UBERON:9000001")
        self.assertEqual(scope.anatomy_ontology, context.ONTOLOGY_UBERON)
        self.assertFalse(scope.schema_only)

    def test_human_schema_placeholder_is_schema_only(self):
        resolution = resolve(human_spec(cell_class=CELL_SCHEMA))
        self.assertEqual(resolution.status, context.STATUS_SCHEMA_ONLY)
        self.assertEqual(resolution.refusal_codes, ())
        self.assertTrue(resolution.context_scope.schema_only)
        self.assertEqual(
            resolution.context_scope.cell_class, context.CL_SCHEMA_PLACEHOLDER
        )
        self.assertEqual(resolution.superclass_matches, ())

    def test_human_context_without_cell_class_is_schema_only(self):
        resolution = resolve(human_spec(cell_class=None))
        self.assertEqual(resolution.status, context.STATUS_SCHEMA_ONLY)
        self.assertIsNone(resolution.context_scope.cell_class)
        self.assertIsNone(resolution.context_scope.cell_class_ontology)
        self.assertIsNone(resolution.context_scope.cell_class_mapping)
        self.assertEqual(resolution.context_scope.anatomy, "UBERON:9000001")

    def test_human_cell_line_only_is_schema_only(self):
        resolution = resolve(human_spec(cell_class=LINE_HUMAN, anatomy=None))
        self.assertEqual(resolution.status, context.STATUS_SCHEMA_ONLY)
        self.assertEqual(resolution.refusal_codes, ())
        self.assertEqual(
            resolution.context_scope.cell_class_mapping,
            context.ONTOLOGY_MAPPING_RESOLVED,
        )

    def test_cell_line_matching_its_own_label_is_not_ambiguous(self):
        resolution = resolve(
            human_spec(
                cell_class=LINE_HUMAN,
                anatomy=None,
                strain_or_line="Synthetic Human Epithelial Cell Line",
            )
        )
        self.assertEqual(resolution.status, context.STATUS_SCHEMA_ONLY)
        self.assertEqual(resolution.refusal_codes, ())
        self.assertEqual(resolution.context_scope.strain_or_line,
                         "Synthetic Human Epithelial Cell Line")

    def test_readiness_is_closed_for_every_status(self):
        resolutions = [
            resolve(make_spec()),
            resolve(human_spec()),
            resolve(human_spec(cell_class=CELL_SCHEMA)),
            resolve(make_spec(cell_class=None)),
            resolve(make_spec(cell_class=CELL_FUNGAL), include_subclasses=True),
        ]
        for resolution in resolutions:
            with self.subTest(status=resolution.status):
                self.assertEqual(set(resolution.readiness), set(context.READINESS_KEYS))
                for key in context.READINESS_KEYS:
                    self.assertIs(resolution.readiness[key], False)
                self.assertFalse(resolution.executable)
                self.assertFalse(resolution.evidence_admitted)
                payload = resolution.to_dict()
                self.assertIs(payload["executable"], False)
                self.assertIs(payload["evidence_admitted"], False)
                self.assertEqual(payload["readiness"], dict.fromkeys(context.READINESS_KEYS, False))

    def test_resolution_digest_is_deterministic(self):
        spec = make_spec()
        first = resolve(spec)
        second = resolve(context.CellContextSpec.from_dict(spec.to_dict()))
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertRegex(first.digest, SHA256_TEXT)
        self.assertEqual(
            first.digest, context.resolve_context(spec, context.load_registry(FIXTURES)).digest
        )

    def test_resolution_is_json_serializable_without_local_paths(self):
        resolution = resolve(human_spec())
        payload = resolution.to_dict()
        encoded = json.dumps(payload)
        self.assertNotIn("/Users/", encoded)
        self.assertNotIn(str(ROOT), encoded)
        self.assertEqual(payload["schema"], context.CONTEXT_RESOLUTION_SCHEMA)
        self.assertEqual(payload["ontology_versions"], dict(ALL_VERSIONS))
        self.assertEqual(payload["status"], context.STATUS_VALID)

    def test_evidence_scope_is_never_upgraded(self):
        catalog = resolve(make_spec(evidence_scope=context.EVIDENCE_CATALOG_ONLY))
        evidence = resolve(make_spec(evidence_scope=context.EVIDENCE_SGD))
        self.assertEqual(catalog.evidence_scope, context.EVIDENCE_CATALOG_ONLY)
        self.assertEqual(evidence.evidence_scope, context.EVIDENCE_SGD)
        self.assertFalse(evidence.evidence_admitted)


# ---------------------------------------------------------------------------
# Refusals


class RefusalTests(unittest.TestCase):
    def _assert_refused(self, resolution, code):
        self.assertEqual(resolution.status, context.STATUS_REFUSED)
        self.assertIn(code, resolution.refusal_codes)
        for refusal in resolution.refusals:
            self.assertIn(refusal.code, context.REFUSAL_ORDER)
            self.assertTrue(refusal.path.startswith("/"))
            self.assertTrue(refusal.detail.strip())

    def test_yeast_requires_fungal_yeast_scope(self):
        missing = resolve(make_spec(cell_class=None))
        self._assert_refused(missing, context.REFUSAL_YEAST_SCOPE_REQUIRED)
        generic = resolve(make_spec(cell_class=CELL_GENERIC))
        self._assert_refused(generic, context.REFUSAL_YEAST_SCOPE_REQUIRED)
        self.assertIn(context.REFUSAL_YEAST_SCOPE_REQUIRED, codes(generic))

    def test_context_taxon_mismatch(self):
        yeast_with_human = resolve(make_spec(cell_class=CELL_HUMAN))
        self._assert_refused(yeast_with_human, context.REFUSAL_CONTEXT_TAXON_MISMATCH)
        human_with_yeast = resolve(human_spec(cell_class=CELL_YEAST, anatomy=None))
        self._assert_refused(human_with_yeast, context.REFUSAL_CONTEXT_TAXON_MISMATCH)

    def test_anatomy_taxon_mismatch(self):
        yeast_anatomy = resolve(make_spec(anatomy=TISSUE_HUMAN))
        self._assert_refused(yeast_anatomy, context.REFUSAL_ANATOMY_TAXON_MISMATCH)
        human_non_human_anatomy = resolve(human_spec(anatomy=TISSUE_NON_HUMAN))
        self._assert_refused(human_non_human_anatomy, context.REFUSAL_ANATOMY_TAXON_MISMATCH)

    def test_cross_species_batch_is_refused(self):
        yeast = make_spec()
        human = human_spec()
        resolutions = context.resolve_contexts([yeast, human], REGISTRY)
        self.assertEqual(len(resolutions), 2)
        for resolution in resolutions:
            self._assert_refused(resolution, context.REFUSAL_CROSS_SPECIES_CONTEXT)
            self.assertEqual(resolution.refusal_codes, (context.REFUSAL_CROSS_SPECIES_CONTEXT,))
            self.assertEqual(resolution.superclass_matches, ())
        self.assertNotEqual(resolutions[0].digest, resolutions[1].digest)

    def test_single_species_batch_resolves_independently(self):
        first = context.CellContextSpec.from_dict(make_spec().to_dict())
        second = context.CellContextSpec.from_dict(make_spec().to_dict())
        resolutions = context.resolve_contexts([first, second], REGISTRY)
        self.assertEqual([item.status for item in resolutions], [context.STATUS_VALID] * 2)
        self.assertEqual(len({item.digest for item in resolutions}), 1)

    def test_batch_entry_point_is_strict(self):
        _expect_contract_error(context.resolve_contexts, [], REGISTRY)
        _expect_contract_error(context.resolve_contexts, [make_spec(), "not a spec"], REGISTRY)
        _expect_contract_error(context.resolve_contexts, "not a sequence", REGISTRY)
        _expect_contract_error(context.resolve_contexts, [make_spec()], object())
        _expect_contract_error(
            context.resolve_contexts, [make_spec()], REGISTRY, include_subclasses="yes"
        )

    def test_ambiguous_cell_context_cl_vs_clo(self):
        resolution = resolve(
            human_spec(strain_or_line="CLO:9000001")
        )
        self._assert_refused(resolution, context.REFUSAL_AMBIGUOUS_CELL_CONTEXT)
        by_label = resolve(human_spec(strain_or_line="Synthetic Human T Cell Line"))
        self._assert_refused(by_label, context.REFUSAL_AMBIGUOUS_CELL_CONTEXT)

    def test_ambiguous_cell_context_two_cell_lines(self):
        resolution = resolve(human_spec(cell_class=LINE_HUMAN, strain_or_line="CLO:9000002"))
        self._assert_refused(resolution, context.REFUSAL_AMBIGUOUS_CELL_CONTEXT)

    def test_human_evidence_without_specific_cl(self):
        placeholder = resolve(
            human_spec(cell_class=CELL_SCHEMA, evidence_scope=context.EVIDENCE_SGD)
        )
        self._assert_refused(
            placeholder, context.REFUSAL_HUMAN_EVIDENCE_WITHOUT_SPECIFIC_CL
        )
        absent = resolve(
            human_spec(cell_class=None, anatomy=None, evidence_scope=context.EVIDENCE_SGD)
        )
        self._assert_refused(
            absent, context.REFUSAL_HUMAN_EVIDENCE_WITHOUT_SPECIFIC_CL
        )

    def test_human_evidence_is_unsupported_in_phase_one(self):
        resolution = resolve(human_spec(evidence_scope=context.EVIDENCE_SGD))
        self._assert_refused(resolution, context.REFUSAL_HUMAN_EVIDENCE_UNSUPPORTED)

    def test_unknown_ontology_term_is_unresolved(self):
        unknown = context.OntologyTerm(
            ontology=context.ONTOLOGY_INTERNAL,
            term_id="CYTOWEAVE:unknown_cell",
            label="unknown cell",
            parent_id=None,
            taxon_scope=context.YEAST_TAXON_ID,
        )
        resolution = resolve(make_spec(cell_class=unknown))
        self.assertEqual(resolution.status, context.STATUS_UNRESOLVED)
        self.assertEqual(resolution.refusal_codes, (context.REFUSAL_UNKNOWN_ONTOLOGY_TERM,))
        self.assertEqual(resolution.unresolved_term_ids, ("CYTOWEAVE:unknown_cell",))
        self.assertIsNone(resolution.context_scope.cell_class)
        self.assertIsNone(resolution.context_scope.cell_class_ontology)
        payload = resolution.to_dict()
        self.assertEqual(payload["unresolved_term_ids"], ["CYTOWEAVE:unknown_cell"])
        scope_payload = json.dumps(payload["context_scope"])
        self.assertNotIn("unknown cell", scope_payload)
        self.assertNotIn("label", scope_payload)
        self.assertIsNone(REGISTRY.lookup(context.ONTOLOGY_INTERNAL, "CYTOWEAVE:unknown_cell"))

    def test_unknown_human_ontology_term_is_unresolved(self):
        unknown = context.OntologyTerm(
            ontology=context.ONTOLOGY_CL,
            term_id="CL:9999999",
            label="unknown human cell",
            parent_id=None,
            taxon_scope=context.HUMAN_TAXON_ID,
        )
        resolution = resolve(human_spec(cell_class=unknown, anatomy=None))
        self.assertEqual(resolution.status, context.STATUS_UNRESOLVED)
        self.assertEqual(resolution.refusal_codes, (context.REFUSAL_UNKNOWN_ONTOLOGY_TERM,))
        self.assertEqual(resolution.unresolved_term_ids, ("CL:9999999",))

    def test_unknown_anatomy_term_is_unresolved(self):
        unknown = context.OntologyTerm(
            ontology=context.ONTOLOGY_UBERON,
            term_id="UBERON:9999999",
            label="unknown tissue",
            parent_id=None,
            taxon_scope=context.HUMAN_TAXON_ID,
        )
        resolution = resolve(human_spec(anatomy=unknown))
        self.assertEqual(resolution.status, context.STATUS_UNRESOLVED)
        self.assertIsNone(resolution.context_scope.anatomy)
        self.assertEqual(resolution.unresolved_term_ids, ("UBERON:9999999",))

    def test_unknown_cell_line_identifier_is_unresolved(self):
        resolution = resolve(
            human_spec(anatomy=None, strain_or_line="CLO:9999999")
        )
        self.assertEqual(resolution.status, context.STATUS_UNRESOLVED)
        self.assertEqual(resolution.unresolved_term_ids, ("CLO:9999999",))

    def test_ontology_version_mismatch(self):
        versions = dict(ALL_VERSIONS)
        versions[context.ONTOLOGY_INTERNAL] = "other-release/9"
        resolution = resolve(make_spec(ontology_versions=versions))
        self._assert_refused(resolution, context.REFUSAL_ONTOLOGY_VERSION_MISMATCH)
        refusal = next(
            item for item in resolution.refusals
            if item.code == context.REFUSAL_ONTOLOGY_VERSION_MISMATCH
        )
        self.assertEqual(refusal.path, "/ontology_versions/cytoweave_scope")

    def test_ontology_version_missing(self):
        resolution = resolve(make_spec(ontology_versions={"CL": ALL_VERSIONS["CL"]}))
        self._assert_refused(resolution, context.REFUSAL_ONTOLOGY_VERSION_MISSING)

    def test_ontology_term_mismatch_prevents_taxon_scope_forgery(self):
        forged = context.OntologyTerm(
            ontology=context.ONTOLOGY_CL,
            term_id=CELL_HUMAN.term_id,
            label=CELL_HUMAN.label,
            parent_id=CELL_HUMAN.parent_id,
            taxon_scope=context.YEAST_TAXON_ID,
        )
        resolution = resolve(make_spec(cell_class=forged))
        self._assert_refused(resolution, context.REFUSAL_ONTOLOGY_TERM_MISMATCH)
        self.assertEqual(resolution.context_scope.cell_class, "CL:9000001")

    def test_ontology_term_mismatch_prevents_label_forgery(self):
        forged = context.OntologyTerm(
            ontology=context.ONTOLOGY_CL,
            term_id=CELL_HUMAN.term_id,
            label="fabricated label",
            parent_id=CELL_HUMAN.parent_id,
            taxon_scope=context.HUMAN_TAXON_ID,
        )
        resolution = resolve(human_spec(cell_class=forged))
        self._assert_refused(resolution, context.REFUSAL_ONTOLOGY_TERM_MISMATCH)

    def test_refusals_are_canonical_and_deterministic(self):
        resolution = resolve(make_spec(cell_class=CELL_HUMAN))
        ordered = tuple(sorted(resolution.refusals, key=context._refusal_sort_key))
        self.assertEqual(resolution.refusals, ordered)
        self.assertEqual(
            [item.code for item in resolution.refusals],
            [item.code for item in resolve(make_spec(cell_class=CELL_HUMAN)).refusals],
        )
        self.assertEqual(
            resolution.digest, resolve(make_spec(cell_class=CELL_HUMAN)).digest
        )

    def test_refused_context_never_expands(self):
        resolution = resolve(make_spec(cell_class=CELL_GENERIC), include_subclasses=True)
        self.assertTrue(resolution.context_scope.superclass_queried)
        self.assertFalse(resolution.context_scope.matched_via_superclass)
        self.assertEqual(resolution.context_scope.expanded_cell_class_ids, ())
        self.assertEqual(resolution.superclass_matches, ())

    def test_refusal_codes_vocabulary_is_declared(self):
        self.assertEqual(len(context.REFUSAL_CODES), len(set(context.REFUSAL_CODES)))
        for resolution in (
            resolve(make_spec(cell_class=None)),
            resolve(make_spec(cell_class=CELL_HUMAN)),
            resolve(human_spec(evidence_scope=context.EVIDENCE_SGD)),
        ):
            for code in resolution.refusal_codes:
                self.assertIn(code, context.REFUSAL_ORDER)

    def test_resolution_and_refusal_are_strictly_immutable(self):
        resolution = resolve(make_spec())
        with self.assertRaises(FrozenInstanceError):
            resolution.status = "refused"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            resolution.context_scope.taxon_id = 9606  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Superclass retrieval and executability


class SuperclassTests(unittest.TestCase):
    def test_fungal_query_expands_to_yeast(self):
        resolution = resolve(
            make_spec(cell_class=CELL_FUNGAL, evidence_scope=context.EVIDENCE_CATALOG_ONLY),
            include_subclasses=True,
        )
        self.assertEqual(resolution.status, context.STATUS_VALID)
        self.assertTrue(resolution.context_scope.superclass_queried)
        self.assertTrue(resolution.matched_via_superclass)
        self.assertEqual(
            resolution.context_scope.expanded_cell_class_ids,
            (context.YEAST_CELL_SCOPE,),
        )
        self.assertEqual(
            [item.term_id for item in resolution.superclass_matches],
            [context.FUNGAL_CELL_SCOPE, context.YEAST_CELL_SCOPE],
        )
        self.assertEqual(
            [item.matched_via_superclass for item in resolution.superclass_matches],
            [False, True],
        )

    def test_cl_root_query_expands_to_specific_terms(self):
        resolution = resolve(
            human_spec(cell_class=CELL_SCHEMA, anatomy=None),
            include_subclasses=True,
        )
        self.assertEqual(resolution.status, context.STATUS_SCHEMA_ONLY)
        self.assertTrue(resolution.matched_via_superclass)
        self.assertEqual(
            [item.term_id for item in resolution.superclass_matches],
            ["CL:0000000", "CL:9000001", "CL:9000002"],
        )
        self.assertEqual(
            [item.matched_via_superclass for item in resolution.superclass_matches],
            [False, True, True],
        )

    def test_leaf_query_does_not_expand(self):
        resolution = resolve(make_spec(), include_subclasses=True)
        self.assertTrue(resolution.context_scope.superclass_queried)
        self.assertFalse(resolution.matched_via_superclass)
        self.assertEqual(resolution.context_scope.expanded_cell_class_ids, ())
        self.assertEqual(
            [item.term_id for item in resolution.superclass_matches],
            [context.YEAST_CELL_SCOPE],
        )
        self.assertEqual(
            [item.matched_via_superclass for item in resolution.superclass_matches],
            [False],
        )

    def test_no_expansion_without_explicit_request(self):
        resolution = resolve(make_spec(cell_class=CELL_FUNGAL))
        self.assertFalse(resolution.context_scope.superclass_queried)
        self.assertFalse(resolution.matched_via_superclass)
        self.assertEqual(resolution.superclass_matches, ())
        self.assertEqual(resolution.context_scope.expanded_cell_class_ids, ())

    def test_expanded_matches_are_never_executable(self):
        resolution = resolve(make_spec(cell_class=CELL_FUNGAL), include_subclasses=True)
        self.assertTrue(all(item.executable is False for item in resolution.superclass_matches))
        audit = context.audit_executability(resolution)
        self.assertIs(audit["executable"], False)
        self.assertIs(audit["evidence_admitted"], False)
        self.assertEqual(audit["superclass_matches_executable"], [])
        self.assertEqual(audit["admissible_operations"], [])
        self.assertIs(audit["numeric_entry_available"], False)
        self.assertEqual(audit["open_readiness"], [])

    def test_superclass_expansion_does_not_inherit_evidence(self):
        expanded = resolve(make_spec(cell_class=CELL_FUNGAL), include_subclasses=True)
        self.assertFalse(expanded.evidence_admitted)
        payload = expanded.to_dict()
        for key in ("evidence", "evidence_refs", "candidates", "catalog_query_ready"):
            self.assertNotIn(key, payload)
        self.assertEqual(payload["evidence_scope"], context.EVIDENCE_SGD)
        self.assertEqual(payload["readiness"], dict.fromkeys(context.READINESS_KEYS, False))
        # The requested fungal scope is also admitted on its own; expansion adds
        # retrieval scope only, never a stronger claim.
        direct = resolve(make_spec(cell_class=CELL_FUNGAL))
        self.assertEqual(direct.digest != expanded.digest, True)

    def test_refuse_execution_never_calls_the_operation(self):
        operation = mock.Mock(return_value="executed")
        for spec in (make_spec(), make_spec(cell_class=CELL_FUNGAL)):
            resolution = resolve(spec, include_subclasses=True)
            with self.assertRaises(context.ContextExecutabilityError):
                context.refuse_execution(resolution, operation)
            operation.assert_not_called()
            with self.assertRaises(context.ContextExecutabilityError):
                context.refuse_execution(resolution)
        self.assertEqual(operation.call_count, 0)

    def test_audit_is_closed_for_every_status(self):
        cases = (
            resolve(make_spec()),
            resolve(human_spec(cell_class=CELL_SCHEMA)),
            resolve(make_spec(cell_class=None)),
            resolve(make_spec(cell_class=CELL_FUNGAL), include_subclasses=True),
        )
        for resolution in cases:
            with self.subTest(status=resolution.status):
                audit = context.audit_executability(resolution)
                self.assertIs(audit["executable"], False)
                self.assertEqual(audit["open_readiness"], [])
                self.assertEqual(audit["admissible_operations"], [])
                self.assertIs(audit["numeric_entry_available"], False)

    def test_forged_readiness_is_rejected(self):
        resolution = resolve(make_spec())
        open_readiness = dict.fromkeys(context.READINESS_KEYS, False)
        open_readiness["catalog_query_ready"] = True
        _expect_contract_error(dataclasses.replace, resolution, readiness=open_readiness)
        with self.assertRaises(ContractError):
            dataclasses.replace(
                resolution.context_scope, matched_via_superclass=True
            )
        forged_scope = dataclasses.replace(
            resolution.context_scope,
            matched_via_superclass=True,
            expanded_cell_class_ids=(context.YEAST_CELL_SCOPE,),
        )
        _expect_contract_error(dataclasses.replace, resolution, context_scope=forged_scope)

    def test_forged_executable_match_is_rejected(self):
        _expect_contract_error(
            context.SuperclassMatch,
            ontology=context.ONTOLOGY_INTERNAL,
            term_id=context.YEAST_CELL_SCOPE,
            label="yeast cell",
            parent_id=context.FUNGAL_CELL_SCOPE,
            matched_via_superclass=True,
            executable=True,
        )

    def test_audit_rejects_non_resolution_objects(self):
        _expect_contract_error(context.audit_executability, make_spec())
        _expect_contract_error(context.refuse_execution, "not a resolution")

    def test_refuse_execution_rejects_non_callable_operation(self):
        resolution = resolve(make_spec())
        _expect_contract_error(context.refuse_execution, resolution, "not-callable")

    def test_entry_points_reject_wrong_types(self):
        _expect_contract_error(context.resolve_context, make_spec().to_dict(), REGISTRY)
        _expect_contract_error(context.resolve_context, make_spec(), "registry")
        _expect_contract_error(
            context.resolve_context, make_spec(), REGISTRY, include_subclasses="yes"
        )
        _expect_contract_error(context.resolve_contexts, [], "registry")

    def test_resolution_constructor_rejects_forged_status(self):
        resolution = resolve(make_spec())
        _expect_contract_error(dataclasses.replace, resolution, status=context.STATUS_REFUSED)
        _expect_contract_error(dataclasses.replace, resolution, status="GO")
        _expect_contract_error(
            dataclasses.replace, resolution, evidence_scope=context.EVIDENCE_CATALOG_ONLY
        )
        _expect_contract_error(
            dataclasses.replace, resolution, unresolved_term_ids=("CL:9999999",)
        )

    def test_fixture_helpers_require_a_directory(self):
        with tempfile.TemporaryDirectory() as raw:
            missing = Path(raw) / "missing"
            _expect_contract_error(context.fixture_digests, missing)
            _expect_contract_error(context.check_fixture, missing)
            _expect_contract_error(context.load_registry, missing)

    def test_write_fixture_rejects_non_term_entries(self):
        with tempfile.TemporaryDirectory() as raw:
            _expect_contract_error(
                context.write_fixture, Path(raw), terms=(CELL_HUMAN, {"term_id": "CL:1"})
            )

    def test_expansion_is_deterministic(self):
        first = resolve(make_spec(cell_class=CELL_FUNGAL), include_subclasses=True)
        second = resolve(make_spec(cell_class=CELL_FUNGAL), include_subclasses=True)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(
            first.context_scope.expanded_cell_class_ids,
            tuple(sorted(first.context_scope.expanded_cell_class_ids)),
        )


# ---------------------------------------------------------------------------
# Offline / no-network / no-database guarantees


class OfflineIsolationTests(unittest.TestCase):
    def _imported_modules(self) -> set[str]:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
        return names

    def test_module_imports_no_network_database_or_clock_modules(self):
        imported = self._imported_modules()
        self.assertEqual(imported & NETWORK_MODULES, set())
        self.assertEqual(imported & DATABASE_MODULES, set())
        self.assertEqual(imported & CLOCK_MODULES, set())

    def test_module_has_no_network_or_database_calls(self):
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        forbidden = {
            "urlopen",
            "create_connection",
            "connect",
            "getaddrinfo",
            "request",
            "sqlite3",
            "urlretrieve",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, forbidden, f"forbidden call at line {node.lineno}")
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, {"urlopen", "sqlite3"})

    def test_load_resolve_and_check_never_touch_the_network(self):
        def explode(*args, **kwargs):
            raise AssertionError("network access attempted")

        with mock.patch.object(socket, "socket", side_effect=explode), mock.patch.object(
            socket, "create_connection", side_effect=explode
        ):
            registry = context.load_registry(FIXTURES)
            resolution = context.resolve_context(make_spec(), registry)
            self.assertEqual(resolution.status, context.STATUS_VALID)
            self.assertTrue(context.check_fixture(FIXTURES)["ok"])
            with tempfile.TemporaryDirectory() as raw:
                context.write_fixture(Path(raw))
                context.load_registry(Path(raw))

    def test_resolution_carries_no_local_path(self):
        payload = json.dumps(resolve(human_spec()).to_dict())
        for marker in ("/Users/", "stage_l_context/terms.json", str(ROOT)):
            self.assertNotIn(marker, payload)

    def test_registry_serialization_carries_no_local_path(self):
        encoded = canonical_json(REGISTRY.to_dict())
        self.assertNotIn(str(ROOT), encoded)
        self.assertNotIn("/Users/", encoded)


if __name__ == "__main__":
    unittest.main()
