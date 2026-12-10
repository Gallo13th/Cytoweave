"""KEGG E4: CC0 synthetic bundle and local-only adapter contract.

Every rejection-matrix row from ``docs/design/stage-h-executable-pathways.md``
§4 is exercised through a mutated copy of the committed fixture.  No test adds
data to the repository fixture and no test reads or writes a real KEGG payload.
"""

from dataclasses import FrozenInstanceError
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import cytoweave as cw
from cytoweave.errors import REGISTERED_ERROR_CODES
from cytoweave.kegg_source import (
    OPTIONAL_TABLES,
    PROJECTION_SCHEMA,
    REQUIRED_TABLES,
    SCHEMA,
    SOURCE_LABELS,
    TABLE_SCHEMAS,
    KeggAdaptationReport,
    KeggCompound,
    KeggEntityMapSpec,
    KeggPathwayProjection,
    KeggReaction,
    KeggSnapshot,
    adapt_kegg_snapshot,
    load_kegg_bundle,
)
import cytoweave.kegg_source as kegg_source


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "kegg_like_cc0"
MANIFEST = FIXTURE / "manifest.json"
DIGEST = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
RELEASE = "kegg-like-cc0-2026.12"
MODULE_ID = "kegg_like_glycolysis_slice"

#: Design-mandated codes this adapter emits; they must be registered.
EMITTED_CODES = (
    "E-DIRECTION-001",
    "E-COMPARTMENT-001",
    "E-STOICH-001",
    "E-REGULATION-001",
    "E-EVIDENCE-001",
    "E-SOURCE-001",
    "E-SOURCE-002",
    "E-SOURCE-003",
    "E-SOURCE-004",
    "E-REF-001",
    "E-UNIT-001",
    "E-SCHEMA-001",
    "E-CONTEXT-001",
)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _set(header, rows, *, identity_column, identity, column, value) -> None:
    column_index = header.index(column)
    identity_index = header.index(identity_column)
    for row in rows:
        if row[identity_index] == identity:
            row[column_index] = value


def _drop(header, rows, *, column, value) -> None:
    column_index = header.index(column)
    rows[:] = [row for row in rows if row[column_index] != value]


class KeggCase(unittest.TestCase):
    """Shared fixture loading and deterministic bundle-mutation helpers."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="kegg-e4-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self._counter = 0
        self.snapshot = load_kegg_bundle(FIXTURE, expected_release=RELEASE, expected_digest=DIGEST)
        self.adapted = self.adapt_snapshot(self.snapshot)

    # -- paths -------------------------------------------------------------

    def new_bundle(self) -> Path:
        self._counter += 1
        target = self.root / f"bundle-{self._counter}"
        shutil.copytree(FIXTURE, target)
        return target

    # -- mutations ---------------------------------------------------------

    def edit_manifest(self, directory: Path, mutate) -> None:
        path = directory / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        mutate(manifest)
        path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def edit_table(self, directory: Path, alias: str, mutate) -> None:
        path = directory / alias
        lines = path.read_text(encoding="utf-8").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        header = lines[0].split("\t")
        rows = [line.split("\t") for line in lines[1:]]
        mutate(header, rows)
        path.write_text(
            "\n".join(["\t".join(header)] + ["\t".join(row) for row in rows]) + "\n",
            encoding="utf-8",
        )

    def rewrite(self, directory: Path) -> str:
        """Recompute per-file digests/sizes and return the new manifest digest."""

        path = directory / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        for alias in sorted(manifest["files"]):
            if Path(alias).name != alias:
                continue
            raw = (directory / alias).read_bytes()
            manifest["files"][alias]["sha256"] = _sha(raw)
            manifest["files"][alias]["bytes"] = len(raw)
        raw = (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        path.write_bytes(raw)
        return _sha(raw)

    def mutated(self, tables=None, manifest=None) -> tuple[Path, str]:
        directory = self.new_bundle()
        for alias, mutate in (tables or {}).items():
            self.edit_table(directory, alias, mutate)
        if manifest is not None:
            self.edit_manifest(directory, manifest)
        return directory, self.rewrite(directory)

    # -- loading / adaptation ---------------------------------------------

    def load(self, directory: Path, digest: str | None = None):
        if digest is None:
            digest = _sha((directory / "manifest.json").read_bytes())
        return load_kegg_bundle(directory, expected_release=RELEASE, expected_digest=digest)

    def adapt_snapshot(self, snapshot, **kwargs):
        variable_unit = kwargs.pop("variable_unit", "mM")
        return adapt_kegg_snapshot(
            snapshot,
            module_id=MODULE_ID,
            module_version="1.0.0",
            variable_unit=variable_unit,
            **kwargs,
        )

    def adapt(self, directory: Path, digest: str | None = None, **kwargs):
        return self.adapt_snapshot(self.load(directory, digest), **kwargs)

    # -- assertions --------------------------------------------------------

    def assertContractCode(self, code: str, function, *args, **kwargs):
        with self.assertRaises(cw.ContractError) as caught:
            function(*args, **kwargs)
        self.assertIn(code, {item.code for item in caught.exception.report.errors})
        return caught.exception

    def assertRejected(self, result, code: str) -> None:
        self.assertIsNone(result.module)
        self.assertIsNone(result.projection)
        self.assertFalse(result.report.module_ready)
        self.assertIsNone(result.report.module_digest)
        self.assertIsNone(result.report.projection_digest)
        self.assertFalse(result.report.readiness["simulate_ready"])
        self.assertTrue(result.report.kinetic_overlay_required)
        self.assertIn(code, {item.code for item in result.report.blocking_conflicts})


class SnapshotTests(KeggCase):
    def test_fixed_synthetic_bundle_metadata_and_per_file_digests(self):
        snapshot = self.snapshot
        self.assertIsInstance(snapshot, KeggSnapshot)
        self.assertEqual(snapshot.schema, SCHEMA)
        self.assertEqual(snapshot.projection, "cytoweave.kegg.snapshot/v1")
        self.assertEqual(snapshot.release, RELEASE)
        self.assertEqual(snapshot.bundle_kind, "synthetic_cc0")
        self.assertEqual(snapshot.license_id, "CC0-1.0")
        self.assertTrue(snapshot.license_id == "CC0-1.0")
        self.assertEqual(snapshot.license_url, "https://creativecommons.org/publicdomain/zero/1.0/")
        self.assertFalse(snapshot.contains_real_kegg_data)
        self.assertEqual(snapshot.organism_code, "syn")
        self.assertIn("synthetic", snapshot.organism_name.lower())
        self.assertIsNone(snapshot.taxon_id)
        self.assertEqual(snapshot.pathway_ids, ("SYN-PW-01",))
        self.assertEqual(snapshot.snapshot_digest, DIGEST)
        self.assertEqual(tuple(sorted(TABLE_SCHEMAS)), tuple(sorted(REQUIRED_TABLES + OPTIONAL_TABLES)))
        self.assertEqual(tuple(sorted(snapshot.source_files)), tuple(sorted(TABLE_SCHEMAS)))
        for alias, record in snapshot.source_files.items():
            raw = (FIXTURE / alias).read_bytes()
            self.assertEqual(record.alias, alias)
            self.assertEqual(record.table_schema, TABLE_SCHEMAS[alias][0])
            self.assertEqual(record.sha256, _sha(raw))
            self.assertEqual(record.byte_size, len(raw))
        self.assertIn("no real KEGG", snapshot.source_statement)
        self.assertEqual(len(snapshot.pathways), 1)
        self.assertEqual(snapshot.pathways[0].pathway_id, "SYN-PW-01")
        self.assertEqual(snapshot.pathways[0].organism_code, "syn")
        self.assertEqual(len(snapshot.compounds), 7)
        self.assertEqual(len(snapshot.reactions), 3)
        self.assertEqual(len(snapshot.regulation_arcs), 2)
        self.assertEqual(len(snapshot.entity_map.entries), 6)
        self.assertEqual(snapshot.entity_map.source, "kegg_like_cc0")
        self.assertEqual(snapshot.entity_map.source_release, RELEASE)
        self.assertEqual(snapshot.entity_map.map_version, "kegg-like-cc0-entity-map-v1")
        for entry in snapshot.entity_map.entries:
            self.assertEqual(entry.relation, "exact")
            self.assertTrue(entry.canonical_id)
            self.assertTrue(entry.evidence)
        self.assertTrue(all(isinstance(item, KeggCompound) for item in snapshot.compounds))
        self.assertTrue(all(isinstance(item, KeggReaction) for item in snapshot.reactions))
        self.assertIsInstance(snapshot.entity_map, KeggEntityMapSpec)
        self.assertIsInstance(self.adapted.report, KeggAdaptationReport)
        self.assertIsInstance(self.adapted.projection, KeggPathwayProjection)

    def test_frozen_objects_and_stable_digests(self):
        with self.assertRaises(FrozenInstanceError):
            self.snapshot.release = "other"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            self.snapshot.entity_map.entries[0].relation = "wide"  # type: ignore[misc]
        replay = load_kegg_bundle(FIXTURE, expected_release=RELEASE, expected_digest=DIGEST)
        self.assertEqual(self.snapshot.entity_map.map_digest, replay.entity_map.map_digest)
        self.assertEqual(
            [item.structure_digest for item in self.snapshot.reactions],
            [item.structure_digest for item in replay.reactions],
        )
        self.assertEqual(self.adapted.report.module_digest, self.adapt_snapshot(replay).report.module_digest)
        self.assertEqual(
            self.adapted.report.projection_digest,
            self.adapt_snapshot(replay).report.projection_digest,
        )
        for code in EMITTED_CODES:
            self.assertIn(code, REGISTERED_ERROR_CODES)
        for name in (
            "KeggSnapshot", "KeggCompound", "KeggReaction", "KeggPathwayProjection",
            "KeggEntityMapSpec", "KeggAdaptationReport", "load_kegg_bundle", "adapt_kegg_snapshot",
        ):
            self.assertIn(name, kegg_source.__all__)
        json.loads(cw.canonical_json(self.snapshot))

    def test_release_and_manifest_bytes_are_pinned(self):
        self.assertContractCode(
            "E-SOURCE-001", load_kegg_bundle, FIXTURE,
            expected_release=RELEASE, expected_digest="0" * 64,
        )
        self.assertContractCode(
            "E-SOURCE-002", load_kegg_bundle, FIXTURE,
            expected_release="other-release", expected_digest=DIGEST,
        )
        self.assertContractCode(
            "E-SCHEMA-001", load_kegg_bundle, FIXTURE,
            expected_release=RELEASE, expected_digest="not-a-digest",
        )
        empty = self.root / "empty"
        empty.mkdir()
        self.assertContractCode(
            "E-SOURCE-001", load_kegg_bundle, empty,
            expected_release=RELEASE, expected_digest=DIGEST,
        )
        self.assertContractCode(
            "E-SOURCE-001", load_kegg_bundle, self.root / "missing",
            expected_release=RELEASE, expected_digest=DIGEST,
        )

    def test_tampered_table_bytes_are_rejected_without_payload_leak(self):
        directory = self.new_bundle()
        target = directory / "reaction.tsv"
        target.write_bytes(target.read_bytes() + b"RAW-KEGG-SECRET-PAYLOAD\n")
        error = self.assertContractCode(
            "E-SOURCE-001", load_kegg_bundle, directory,
            expected_release=RELEASE, expected_digest=DIGEST,
        )
        message = str(error)
        self.assertNotIn(str(self.root), message)
        self.assertNotIn("RAW-KEGG-SECRET-PAYLOAD", message)

    def test_manifest_requires_explicit_license_acknowledgment(self):
        for mutation in (
            lambda manifest: manifest["license"].__setitem__("acknowledged", False),
            lambda manifest: manifest["license"].__setitem__("id", "proprietary"),
        ):
            directory, digest = self.mutated(manifest=mutation)
            self.assertContractCode(
                "E-SOURCE-003", load_kegg_bundle, directory,
                expected_release=RELEASE, expected_digest=digest,
            )
        directory, digest = self.mutated(manifest=lambda manifest: manifest.pop("license"))
        self.assertContractCode(
            "E-SCHEMA-001", load_kegg_bundle, directory,
            expected_release=RELEASE, expected_digest=digest,
        )

    def test_synthetic_bundle_must_not_claim_real_data(self):
        for mutation in (
            lambda manifest: manifest.__setitem__("contains_real_kegg_data", True),
            lambda manifest: manifest.__setitem__(
                "organism", {"code": "hsa", "name": "Homo sapiens", "taxon_id": 9606},
            ),
            lambda manifest: manifest.__setitem__("bundle_kind", "kgml"),
        ):
            directory, digest = self.mutated(manifest=mutation)
            self.assertContractCode(
                "E-SOURCE-003", load_kegg_bundle, directory,
                expected_release=RELEASE, expected_digest=digest,
            )

    def test_local_user_export_path_is_the_same_strict_contract(self):
        def manifest_mutation(manifest):
            manifest["bundle_kind"] = "local_user_export"
            manifest["contains_real_kegg_data"] = True
            manifest["license"] = {
                "id": "KEGG-local-user-acknowledged",
                "acknowledged": True,
                "url": "https://www.kegg.jp/kegg/legal.html",
            }
            manifest["organism"] = {
                "code": "hsa",
                "name": "local user KEGG export organism context",
                "taxon_id": 9606,
            }
            manifest["entity_map"] = {
                "version": "local-kegg-entity-map-v1",
                "source": "KEGG_local_user_export",
            }

        def pathway_mutation(header, rows):
            rows[0][header.index("organism_code")] = "hsa"
            rows[0][header.index("taxon_id")] = "9606"

        directory, digest = self.mutated({"pathway.tsv": pathway_mutation}, manifest_mutation)
        loaded = self.load(directory, digest)
        self.assertEqual(loaded.bundle_kind, "local_user_export")
        self.assertTrue(loaded.contains_real_kegg_data)
        self.assertEqual(loaded.taxon_id, 9606)
        result = self.adapt(directory, digest)
        self.assertIsNotNone(result.module)
        self.assertTrue(result.report.module_ready)
        self.assertEqual(result.report.source, SOURCE_LABELS["local_user_export"])
        self.assertFalse(result.report.readiness["simulate_ready"])
        self.assertEqual(result.module.evidence[0].evidence_level, "curated_database_structure")
        self.assertNotIn(str(self.root), cw.canonical_json(result.report))

        def no_acknowledgment(manifest):
            manifest_mutation(manifest)
            manifest["license"]["acknowledged"] = False

        directory, digest = self.mutated({"pathway.tsv": pathway_mutation}, no_acknowledgment)
        self.assertContractCode(
            "E-SOURCE-003", load_kegg_bundle, directory,
            expected_release=RELEASE, expected_digest=digest,
        )

        def not_real(manifest):
            manifest_mutation(manifest)
            manifest["contains_real_kegg_data"] = False

        directory, digest = self.mutated({"pathway.tsv": pathway_mutation}, not_real)
        self.assertContractCode(
            "E-SOURCE-003", load_kegg_bundle, directory,
            expected_release=RELEASE, expected_digest=digest,
        )

    def test_manifest_and_tables_are_strict(self):
        directory, digest = self.mutated(manifest=lambda manifest: manifest.__setitem__("extra", 1))
        self.assertContractCode(
            "E-SCHEMA-001", load_kegg_bundle, directory,
            expected_release=RELEASE, expected_digest=digest,
        )
        directory, digest = self.mutated(
            manifest=lambda manifest: manifest["files"].__setitem__(
                "../evil.tsv", {"schema": "x", "sha256": "0" * 64, "bytes": 0},
            ),
        )
        self.assertContractCode(
            "E-SCHEMA-001", load_kegg_bundle, directory,
            expected_release=RELEASE, expected_digest=digest,
        )
        directory = self.new_bundle()
        (directory / "extra.tsv").write_text("x\n", encoding="utf-8")
        self.assertContractCode(
            "E-SOURCE-003", load_kegg_bundle, directory,
            expected_release=RELEASE, expected_digest=DIGEST,
        )

        directory = self.new_bundle()
        path = directory / "compound.tsv"
        path.write_text(path.read_text(encoding="utf-8") + "too-many\tcells\n", encoding="utf-8")
        self.assertContractCode(
            "E-SCHEMA-001", load_kegg_bundle, directory,
            expected_release=RELEASE, expected_digest=self.rewrite(directory),
        )

        directory = self.new_bundle()
        manifest_path = directory / "manifest.json"
        text = manifest_path.read_text(encoding="utf-8")
        duplicated = text.replace(
            f'"release": "{RELEASE}",',
            f'"release": "{RELEASE}",\n  "release": "duplicate",',
            1,
        )
        raw = duplicated.encode("utf-8")
        manifest_path.write_bytes(raw)
        self.assertContractCode(
            "E-SCHEMA-001", load_kegg_bundle, directory,
            expected_release=RELEASE, expected_digest=_sha(raw),
        )

        directory = self.new_bundle()
        manifest_path = directory / "manifest.json"
        nonfinite = manifest_path.read_text(encoding="utf-8").replace(
            '"retrieved_at": "2026-12-09"', '"retrieved_at": 1e999',
        )
        raw = nonfinite.encode("utf-8")
        manifest_path.write_bytes(raw)
        self.assertContractCode(
            "E-SCHEMA-001", load_kegg_bundle, directory,
            expected_release=RELEASE, expected_digest=_sha(raw),
        )

    def test_duplicate_and_dangling_records_are_rejected(self):
        def duplicate_reaction(header, rows):
            rows.append(list(rows[0]))

        directory, digest = self.mutated({"reaction.tsv": duplicate_reaction})
        self.assertContractCode(
            "E-SOURCE-003", load_kegg_bundle, directory,
            expected_release=RELEASE, expected_digest=digest,
        )

        def dangling_compound(header, rows):
            _set(header, rows, identity_column="compound_id", identity="SYN-C6", column="compound_id", value="SYN-C99")

        directory, digest = self.mutated({"participant.tsv": dangling_compound})
        self.assertContractCode(
            "E-REF-001", load_kegg_bundle, directory,
            expected_release=RELEASE, expected_digest=digest,
        )

    def test_bundle_is_never_written_back(self):
        directory = self.new_bundle()
        before = {
            path.name: (_sha(path.read_bytes()), path.stat().st_mtime_ns)
            for path in sorted(directory.iterdir())
        }
        loaded = self.load(directory)
        self.adapt_snapshot(loaded)
        after = {
            path.name: (_sha(path.read_bytes()), path.stat().st_mtime_ns)
            for path in sorted(directory.iterdir())
        }
        self.assertEqual(before, after)

    def test_adapter_has_no_network_or_write_back_code(self):
        source = Path(kegg_source.__file__).read_text(encoding="utf-8")
        for forbidden in ("urllib", "requests", "urllib3", "http.client", "socket", "urlopen", "ftplib"):
            self.assertNotIn(forbidden, source)
        self.assertNotIn(".write_bytes(", source)
        self.assertNotIn(".write_text(", source)

    def test_fixture_uses_no_real_kegg_identifier_namespace(self):
        panels = sorted(FIXTURE.glob("*.tsv")) + [MANIFEST]
        real_ids = re.compile(r"\b(?:[CGDR][0-9]{5}|(?:map|ko|[a-z]{3,4})[0-9]{5})\b")
        for path in panels:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(real_ids.search(text), path.name)
        for compound in self.snapshot.compounds:
            self.assertIsNone(kegg_source.REAL_KEGG_ENTITY.fullmatch(compound.compound_id))
        for pathway in self.snapshot.pathways:
            self.assertIsNone(kegg_source.REAL_KEGG_PATHWAY.fullmatch(pathway.pathway_id))


class AdaptationTests(KeggCase):
    def test_exact_structure_adapts_deterministically_to_a_module(self):
        first = self.adapted
        second = self.adapt_snapshot(self.snapshot)
        self.assertIsNotNone(first.module)
        self.assertTrue(first.report.validation.ok)
        self.assertTrue(first.report.module_ready)
        self.assertFalse(first.report.readiness["simulate_ready"])
        self.assertFalse(first.report.readiness["assembly_ready"])
        self.assertTrue(first.report.readiness["kinetic_overlay_required"])
        self.assertTrue(first.report.kinetic_overlay_required)
        self.assertEqual(first.report.conflicts, ())
        self.assertEqual(first.module.module_digest, second.module.module_digest)
        self.assertEqual(cw.canonical_json(first.module), cw.canonical_json(second.module))
        self.assertEqual(first.report.snapshot_digest, DIGEST)
        self.assertEqual(first.report.entity_map_digest, self.snapshot.entity_map.map_digest)
        self.assertEqual(first.module.model.state_order, ("ADP", "ATP", "F16BP", "F6P", "G6P", "Glc"))
        self.assertEqual(first.module.model.channel_order, ())
        self.assertEqual(
            tuple(item.id for item in first.module.model.entities),
            ("Glc", "G6P", "F6P", "ATP", "ADP", "F16BP"),
        )
        self.assertEqual(
            dict(first.module.entity_map_ref),
            {
                "version": "kegg-like-cc0-entity-map-v1",
                "digest": self.snapshot.entity_map.map_digest,
                "source": "kegg_like_cc0",
                "release": RELEASE,
                "pathway_ids": ("SYN-PW-01",),
                "reaction_ids": ("SYN-R1", "SYN-R2", "SYN-R3"),
                "structure_digest": first.module.entity_map_ref["structure_digest"],
            },
        )

    def test_structure_module_carries_no_inferred_rates(self):
        module = self.adapted.module
        self.assertEqual(module.model.channels, ())
        self.assertEqual(module.model.parameters, ())
        self.assertEqual(module.validation["rate_laws"], "absent")
        self.assertEqual(module.validation["channels"], 0)
        self.assertEqual(module.validation["parameters"], 0)
        self.assertFalse(module.validation["database_kinetics_claimed"])
        self.assertTrue(module.validation["kinetic_overlay_required"])
        self.assertFalse(module.validation["simulate_ready"])
        self.assertEqual(module.validation["compartment_policy"], "closed_single_compartment")
        self.assertEqual(module.validation["declared_variable_unit"], "mM")
        evidence = module.evidence[0]
        self.assertEqual(evidence.evidence_level, "project_authored_synthetic_structure")
        self.assertTrue(evidence.metadata["kinetic_overlay_required"])
        self.assertIn("no kinetic", evidence.statement)
        self.assertEqual(
            [item["reaction_id"] for item in evidence.metadata["structure"]],
            ["SYN-R1", "SYN-R2", "SYN-R3"],
        )
        self.assertEqual(
            [item["direction"] for item in evidence.metadata["structure"]],
            ["left-to-right", "left-to-right", "left-to-right"],
        )
        for reaction_structure in evidence.metadata["structure"]:
            self.assertNotIn("rate", reaction_structure)
            self.assertNotIn("parameters", reaction_structure)

    def test_projection_exposes_exact_mapping_and_counts(self):
        projection = self.adapted.projection
        self.assertIsNotNone(projection)
        self.assertEqual(projection.release, RELEASE)
        self.assertEqual(projection.bundle_kind, "synthetic_cc0")
        self.assertEqual(projection.snapshot_digest, DIGEST)
        self.assertEqual(projection.map_digest, self.snapshot.entity_map.map_digest)
        self.assertEqual(projection.organism_code, "syn")
        self.assertIsNone(projection.taxon_id)
        self.assertEqual(projection.pathway_ids, ("SYN-PW-01",))
        self.assertEqual(tuple(item.reaction_id for item in projection.reactions), ("SYN-R1", "SYN-R2", "SYN-R3"))
        self.assertEqual(dict(projection.canonical_by_compound), {
            "SYN-C1": "Glc", "SYN-C2": "G6P", "SYN-C3": "F6P",
            "SYN-C4": "ATP", "SYN-C5": "ADP", "SYN-C6": "F16BP",
        })
        self.assertEqual(len(projection.regulation_evidence_only), 2)
        self.assertTrue(projection.readiness["structure_ready"])
        self.assertFalse(projection.readiness["simulate_ready"])
        self.assertEqual(projection.projection_digest, self.adapt_snapshot(self.snapshot).projection.projection_digest)
        report = self.adapted.report
        self.assertEqual(report.records_read, 12)
        self.assertEqual(report.records_adapted, 9)
        self.assertEqual(report.records_excluded, 3)
        self.assertEqual(report.projection_digest, projection.projection_digest)
        self.assertEqual(report.blocking_conflicts, ())
        self.assertEqual(
            [item.record_type for item in report.exclusions],
            ["compound", "regulation_arc", "regulation_arc"],
        )

    def test_unreferenced_compound_and_regulation_arcs_are_ledgered_exclusions(self):
        report = self.adapted.report
        unreferenced = [item for item in report.exclusions if item.record_type == "compound"]
        self.assertEqual([item.record_id for item in unreferenced], ["SYN-C7"])
        self.assertEqual(unreferenced[0].disposition, "unreferenced")
        arcs = [item for item in report.exclusions if item.record_type == "regulation_arc"]
        self.assertEqual([item.disposition for item in arcs], ["evidence_only", "evidence_only"])
        self.assertEqual(
            [item.record_id for item in arcs], ["SYN-R1<-SYN-C2", "SYN-R3<-SYN-C4"],
        )
        self.assertNotIn("SYN-C7", self.adapted.module.model.state_order)
        self.assertEqual(
            len(self.adapted.module.evidence[0].metadata["regulation_evidence_only"]), 2,
        )

    def test_variable_unit_and_identifiers_are_explicit(self):
        self.assertContractCode(
            "E-UNIT-001", self.adapt_snapshot, self.snapshot, variable_unit="not-a-unit",
        )
        with self.assertRaises(cw.ContractError) as caught:
            adapt_kegg_snapshot(self.snapshot, module_id=" ", module_version="1.0.0", variable_unit="mM")
        self.assertIn("E-SCHEMA-001", {item.code for item in caught.exception.report.errors})
        self.assertContractCode("E-SCHEMA-001", self.adapt_snapshot, object())


class RejectionMatrixTests(KeggCase):
    """One test per row of the design's KEGG E4 rejection matrix."""

    def test_reversible_reaction_without_explicit_direction_is_rejected(self):
        def mutation(header, rows):
            _set(header, rows, identity_column="reaction_id", identity="SYN-R2", column="direction", value="reversible")

        directory, digest = self.mutated({"reaction.tsv": mutation})
        self.assertRejected(self.adapt(directory, digest), "E-DIRECTION-001")

        def missing(header, rows):
            _set(header, rows, identity_column="reaction_id", identity="SYN-R2", column="direction", value="")

        directory, digest = self.mutated({"reaction.tsv": missing})
        self.assertRejected(self.adapt(directory, digest), "E-DIRECTION-001")

    def test_direction_contradicting_the_equation_is_rejected(self):
        def mutation(header, rows):
            _set(
                header, rows, identity_column="reaction_id", identity="SYN-R1",
                column="direction", value="right-to-left",
            )

        directory, digest = self.mutated({"reaction.tsv": mutation})
        self.assertRejected(self.adapt(directory, digest), "E-DIRECTION-001")

    def test_transport_reaction_is_rejected(self):
        def mutation(header, rows):
            _set(header, rows, identity_column="reaction_id", identity="SYN-R1", column="transport", value="1")

        directory, digest = self.mutated({"reaction.tsv": mutation})
        self.assertRejected(self.adapt(directory, digest), "E-COMPARTMENT-001")

    def test_multi_compartment_reaction_is_rejected(self):
        def mutation(header, rows):
            _set(
                header, rows, identity_column="reaction_id", identity="SYN-R1",
                column="compartments", value="cytosol;mitochondrion",
            )

        directory, digest = self.mutated({"reaction.tsv": mutation})
        self.assertRejected(self.adapt(directory, digest), "E-COMPARTMENT-001")

    def test_silently_dropped_currency_metabolite_is_rejected(self):
        def drop_participants(header, rows):
            _drop(header, rows, column="compound_id", value="SYN-C4")

        def drop_map(header, rows):
            _drop(header, rows, column="source_id", value="SYN-C4")

        directory, digest = self.mutated({
            "participant.tsv": drop_participants,
            "entity_map.tsv": drop_map,
        })
        result = self.adapt(directory, digest)
        self.assertRejected(result, "E-STOICH-001")

    def test_stoichiometry_mismatch_is_rejected(self):
        def mutation(header, rows):
            _set(
                header, rows, identity_column="compound_id", identity="SYN-C1",
                column="coefficient", value="2",
            )

        directory, digest = self.mutated({"participant.tsv": mutation})
        self.assertRejected(self.adapt(directory, digest), "E-STOICH-001")

    def test_ec_number_cannot_become_a_single_enzyme(self):
        def mutation(header, rows):
            _set(header, rows, identity_column="reaction_id", identity="SYN-R1", column="accession", value="2.7.1.1")

        directory, digest = self.mutated({"enzyme.tsv": mutation})
        self.assertRejected(self.adapt(directory, digest), "E-EVIDENCE-001")

    def test_ec_to_single_enzyme_scope_is_rejected(self):
        def mutation(header, rows):
            _set(
                header, rows, identity_column="reaction_id", identity="SYN-R1",
                column="enzyme_scope", value="ec_to_single_enzyme",
            )

        directory, digest = self.mutated({"reaction.tsv": mutation})
        self.assertRejected(self.adapt(directory, digest), "E-EVIDENCE-001")

    def test_ko_expansion_is_rejected(self):
        def mutation(header, rows):
            _set(header, rows, identity_column="reaction_id", identity="SYN-R1", column="ko_ids", value="K00001")

        directory, digest = self.mutated({"reaction.tsv": mutation})
        self.assertRejected(self.adapt(directory, digest), "E-REGULATION-001")

        def ko_enzyme(header, rows):
            _set(header, rows, identity_column="reaction_id", identity="SYN-R1", column="accession", value="K00001")

        directory, digest = self.mutated({"enzyme.tsv": ko_enzyme})
        self.assertRejected(self.adapt(directory, digest), "E-REGULATION-001")

        def ko_compound(header, rows):
            _set(
                header, rows, identity_column="compound_id", identity="SYN-C6",
                column="entity_kind", value="ko",
            )

        directory, digest = self.mutated({"compound.tsv": ko_compound})
        self.assertRejected(self.adapt(directory, digest), "E-REGULATION-001")

    def test_glycan_and_drug_expansion_are_rejected(self):
        def glycan(header, rows):
            _set(
                header, rows, identity_column="compound_id", identity="SYN-C6",
                column="entity_kind", value="glycan",
            )

        directory, digest = self.mutated({"compound.tsv": glycan})
        self.assertRejected(self.adapt(directory, digest), "E-SCHEMA-001")

        def drug(header, rows):
            _set(header, rows, identity_column="reaction_id", identity="SYN-R2", column="drug_ids", value="D00001")

        directory, digest = self.mutated({"reaction.tsv": drug})
        self.assertRejected(self.adapt(directory, digest), "E-SCHEMA-001")

    def test_non_exact_entity_mapping_is_rejected(self):
        def mutation(header, rows):
            _set(header, rows, identity_column="source_id", identity="SYN-C1", column="relation", value="narrow")

        directory, digest = self.mutated({"entity_map.tsv": mutation})
        self.assertRejected(self.adapt(directory, digest), "E-SOURCE-004")

    def test_missing_exact_mapping_is_rejected(self):
        def mutation(header, rows):
            _drop(header, rows, column="source_id", value="SYN-C3")

        directory, digest = self.mutated({"entity_map.tsv": mutation})
        self.assertRejected(self.adapt(directory, digest), "E-SOURCE-004")

    def test_duplicate_canonical_mapping_is_rejected(self):
        def mutation(header, rows):
            _set(header, rows, identity_column="source_id", identity="SYN-C2", column="canonical_id", value="Glc")

        directory, digest = self.mutated({"entity_map.tsv": mutation})
        self.assertRejected(self.adapt(directory, digest), "E-SOURCE-004")

    def test_unused_mapping_entry_is_rejected(self):
        def mutation(header, rows):
            rows.append(["SYN-C7", "Bystander", "exact", "synthetic unused map entry"])

        directory, digest = self.mutated({"entity_map.tsv": mutation})
        self.assertRejected(self.adapt(directory, digest), "E-SOURCE-004")

    def test_not_detected_absence_is_not_a_deletion(self):
        def mutation(header, rows):
            _set(header, rows, identity_column="reaction_id", identity="SYN-R2", column="presence", value="not_detected")

        directory, digest = self.mutated({"reaction.tsv": mutation})
        self.assertRejected(self.adapt(directory, digest), "E-EVIDENCE-001")


class BuilderTests(KeggCase):
    def test_builder_regenerates_a_byte_identical_fixture(self):
        target = self.root / "rebuilt"
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src")
        completed = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "data" / "make_kegg_like_fixture.py"), "--output", str(target)],
            cwd=ROOT, env=environment, capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn(DIGEST, completed.stdout)
        committed = sorted(path.name for path in FIXTURE.iterdir())
        rebuilt = sorted(path.name for path in target.iterdir())
        self.assertEqual(committed, rebuilt)
        for name in committed:
            self.assertEqual(
                (FIXTURE / name).read_bytes(), (target / name).read_bytes(), name,
            )
        second = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "data" / "make_kegg_like_fixture.py"), "--output", str(target)],
            cwd=ROOT, env=environment, capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("refusing", second.stderr)

    def test_committed_manifest_matches_builder_constants(self):
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], SCHEMA)
        self.assertEqual(manifest["projection"], PROJECTION_SCHEMA)
        self.assertEqual(set(manifest["files"]), set(REQUIRED_TABLES) | set(OPTIONAL_TABLES))
        self.assertEqual(manifest["bundle_kind"], "synthetic_cc0")
        self.assertFalse(manifest["contains_real_kegg_data"])
        self.assertEqual(manifest["pathway_ids"], ["SYN-PW-01"])
        self.assertEqual(manifest["entity_map"]["source"], "kegg_like_cc0")
        self.assertTrue(manifest["license"]["acknowledged"])


if __name__ == "__main__":
    unittest.main()
