"""Rhea structure-only snapshots and Drosophila enzyme-evidence gates."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import cytoweave as cw


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "rhea_dme_metabolite_pathways"
SNAPSHOT = FIXTURE / "snapshot.json"
DIGEST = hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()
ANALYTES = ("GABA", "β-Alanine", "Xanthine", "Valine", "UMP", "UDP- glucose", "UTP", "UDP")


class RheaCase(unittest.TestCase):
    def setUp(self):
        self.snapshot = cw.load_rhea_snapshot(
            SNAPSHOT, expected_release="2026_04", expected_digest=DIGEST,
        )

    def assertCode(self, code, function, *args, **kwargs):
        with self.assertRaises(cw.ContractError) as caught:
            function(*args, **kwargs)
        self.assertIn(code, {item.code for item in caught.exception.report.errors})
        return caught.exception

    def changed_map(self, entries):
        return replace(self.snapshot, entity_map=replace(self.snapshot.entity_map, entries=tuple(entries)))


class SnapshotTests(RheaCase):
    def test_fixed_sources_and_reaction_structure(self):
        self.assertEqual(self.snapshot.release, "2026_04")
        self.assertEqual(self.snapshot.uniprot_release, "2026_04")
        self.assertEqual(self.snapshot.license, "CC BY 4.0")
        self.assertEqual(len(self.snapshot.source_documents), 6)
        self.assertEqual(
            tuple(item.reaction_id for item in self.snapshot.records),
            ("RHEA:19890", "RHEA:24401", "RHEA:25099"),
        )
        for reaction in self.snapshot.records:
            self.assertEqual(reaction.direction, "left-to-right")
            self.assertEqual(len(reaction.enzymes), 1)
            enzyme = reaction.enzymes[0]
            self.assertEqual(enzyme.taxon_id, 7227)
            self.assertEqual(enzyme.catalyzed_reaction_id, reaction.master_id)
            self.assertIn("unreviewed", enzyme.review_status)
            self.assertTrue(enzyme.evidence_codes)
        udp_sugar = self.snapshot.records[0]
        self.assertEqual(
            {item.chebi_id for item in udp_sugar.products}, {"CHEBI:33019", "CHEBI:58885"},
        )
        self.assertTrue(all(item.coefficient == 1 for item in udp_sugar.reactants + udp_sugar.products))

    def test_snapshot_and_raw_source_bytes_are_pinned(self):
        self.assertCode(
            "E-SOURCE-001", cw.load_rhea_snapshot, SNAPSHOT,
            expected_release="2026_04", expected_digest="0" * 64,
        )
        with tempfile.TemporaryDirectory(prefix="rhea-source-", dir=ROOT / "working") as temporary:
            target = Path(temporary) / FIXTURE.name
            shutil.copytree(FIXTURE, target)
            source = target / "source" / "rhea_participants.json"
            source.write_bytes(source.read_bytes() + b"\n")
            self.assertCode(
                "E-SOURCE-001", cw.load_rhea_snapshot, target / "snapshot.json",
                expected_release="2026_04", expected_digest=DIGEST,
            )

    def test_loader_rejects_duplicate_reaction_ids(self):
        payload = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        payload["records"].append(payload["records"][0])
        with tempfile.TemporaryDirectory(prefix="rhea-duplicate-", dir=ROOT / "working") as temporary:
            fixture = Path(temporary) / FIXTURE.name
            shutil.copytree(FIXTURE, fixture)
            target = fixture / "snapshot.json"
            target.write_text(json.dumps(payload), encoding="utf-8")
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            self.assertCode(
                "E-SOURCE-CONFLICT", cw.load_rhea_snapshot, target,
                expected_release="2026_04", expected_digest=digest,
            )


class ProjectionTests(RheaCase):
    def test_projection_links_four_measured_metabolites_without_kinetics(self):
        projection = cw.adapt_rhea_snapshot(self.snapshot, observed_analytes=ANALYTES)
        self.assertEqual(projection.mapped_analytes, ("UMP", "UDP- glucose", "UTP", "UDP"))
        self.assertEqual(projection.unmapped_analytes, ("GABA", "β-Alanine", "Xanthine", "Valine"))
        self.assertEqual(projection.canonical_by_chebi["CHEBI:58885"], "UDP- glucose")
        self.assertEqual(len(projection.reactions), 3)
        self.assertTrue(projection.readiness["structure_ready"])
        self.assertTrue(projection.readiness["observation_mapping_ready"])
        for gate in ("simulation_ready", "fit_ready", "identify_ready"):
            self.assertFalse(projection.readiness[gate])
        replay = cw.adapt_rhea_snapshot(self.snapshot, observed_analytes=ANALYTES)
        self.assertEqual(projection.projection_digest, replay.projection_digest)

    def test_duplicate_reactions_cannot_bypass_adapter(self):
        changed = replace(self.snapshot, records=(self.snapshot.records[0],) * 2)
        self.assertCode("E-SOURCE-CONFLICT", cw.adapt_rhea_snapshot, changed, observed_analytes=ANALYTES)

    def test_non_exact_mapping_is_rejected(self):
        first = self.snapshot.entity_map.entries[0]
        entries = (replace(first, relation="narrow"),) + self.snapshot.entity_map.entries[1:]
        self.assertCode(
            "E-ENTITY-MAP-001", cw.adapt_rhea_snapshot, self.changed_map(entries), observed_analytes=ANALYTES,
        )

    def test_duplicate_mapping_is_rejected(self):
        first = self.snapshot.entity_map.entries[0]
        entries = self.snapshot.entity_map.entries + (first,)
        self.assertCode(
            "E-ENTITY-MAP-001", cw.adapt_rhea_snapshot, self.changed_map(entries), observed_analytes=ANALYTES,
        )

    def test_missing_mapping_for_named_observed_participant_is_rejected(self):
        entries = tuple(item for item in self.snapshot.entity_map.entries if item.canonical_id != "UDP")
        self.assertCode(
            "E-ENTITY-MAP-001", cw.adapt_rhea_snapshot, self.changed_map(entries), observed_analytes=ANALYTES,
        )

    def test_context_mismatch_is_rejected(self):
        self.assertCode(
            "E-CONTEXT-001", cw.adapt_rhea_snapshot, self.snapshot,
            observed_analytes=ANALYTES, context_taxon_id=9606,
        )

    def test_missing_enzyme_evidence_is_rejected(self):
        first = self.snapshot.records[0]
        changed = replace(self.snapshot, records=(replace(first, enzymes=()),) + self.snapshot.records[1:])
        self.assertCode("E-SOURCE-003", cw.adapt_rhea_snapshot, changed, observed_analytes=ANALYTES)

    def test_enzyme_must_catalyze_the_declared_master_reaction(self):
        first = self.snapshot.records[0]
        enzyme = replace(first.enzymes[0], catalyzed_reaction_id="RHEA:24400")
        changed = replace(
            self.snapshot,
            records=(replace(first, enzymes=(enzyme,)),) + self.snapshot.records[1:],
        )
        self.assertCode("E-REF-001", cw.adapt_rhea_snapshot, changed, observed_analytes=ANALYTES)


if __name__ == "__main__":
    unittest.main()
