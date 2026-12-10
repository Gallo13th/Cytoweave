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

    def loaded_with(self, mutate):
        """Load the pinned fixture after a deterministic JSON-level mutation."""

        payload = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        mutate(payload)
        with tempfile.TemporaryDirectory(prefix="rhea-mutation-") as temporary:
            target = Path(temporary) / FIXTURE.name
            shutil.copytree(FIXTURE, target)
            snapshot_path = target / "snapshot.json"
            snapshot_path.write_text(json.dumps(payload), encoding="utf-8")
            digest = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
            return cw.load_rhea_snapshot(
                snapshot_path, expected_release="2026_04", expected_digest=digest,
            )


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
        with tempfile.TemporaryDirectory(prefix="rhea-source-") as temporary:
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
        with tempfile.TemporaryDirectory(prefix="rhea-duplicate-") as temporary:
            fixture = Path(temporary) / FIXTURE.name
            shutil.copytree(FIXTURE, fixture)
            target = fixture / "snapshot.json"
            target.write_text(json.dumps(payload), encoding="utf-8")
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            self.assertCode(
                "E-SOURCE-003", cw.load_rhea_snapshot, target,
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
        self.assertCode("E-SOURCE-003", cw.adapt_rhea_snapshot, changed, observed_analytes=ANALYTES)

    def test_non_exact_mapping_is_rejected(self):
        first = self.snapshot.entity_map.entries[0]
        entries = (replace(first, relation="narrow"),) + self.snapshot.entity_map.entries[1:]
        self.assertCode(
            "E-SOURCE-004", cw.adapt_rhea_snapshot, self.changed_map(entries), observed_analytes=ANALYTES,
        )

    def test_duplicate_mapping_is_rejected(self):
        first = self.snapshot.entity_map.entries[0]
        entries = self.snapshot.entity_map.entries + (first,)
        self.assertCode(
            "E-SOURCE-004", cw.adapt_rhea_snapshot, self.changed_map(entries), observed_analytes=ANALYTES,
        )

    def test_missing_mapping_for_named_observed_participant_is_rejected(self):
        entries = tuple(item for item in self.snapshot.entity_map.entries if item.canonical_id != "UDP")
        self.assertCode(
            "E-SOURCE-004", cw.adapt_rhea_snapshot, self.changed_map(entries), observed_analytes=ANALYTES,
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



class DirectionAndMetadataTests(RheaCase):
    """Stage H-1: Rhea direction resolution plus optional role/compartment/EC."""

    def first_record(self, payload):
        return payload["records"][0]

    def test_legacy_fixture_keeps_declared_left_to_right_and_implicit_roles(self):
        projection = cw.adapt_rhea_snapshot(self.snapshot, observed_analytes=ANALYTES)
        self.assertEqual(
            tuple(item.direction for item in projection.reactions),
            ("left-to-right", "left-to-right", "left-to-right"),
        )
        self.assertTrue(all(item.direction_basis == "declared_direction" for item in projection.reactions))
        self.assertEqual(
            tuple(item.reaction_id for item in projection.direction_records),
            ("RHEA:19890", "RHEA:24401", "RHEA:25099"),
        )
        self.assertEqual(projection.ec_numbers, ())
        self.assertEqual(projection.compartments, ())
        first_annotations = tuple(
            item for item in projection.participant_annotations
            if item.reaction_id == projection.reactions[0].reaction_id
        )
        self.assertTrue(first_annotations)
        self.assertTrue(all(item.role in {"substrate", "product"} for item in first_annotations))
        self.assertTrue(all(item.compartment == "" for item in first_annotations))

    def test_right_to_left_directional_record_is_accepted(self):
        def mutate(payload):
            self.first_record(payload)["direction"] = "right-to-left"

        snapshot = self.loaded_with(mutate)
        reaction = snapshot.records[0]
        self.assertEqual(reaction.direction, "right-to-left")
        self.assertEqual(reaction.master_direction, "right-to-left")
        self.assertEqual(reaction.direction_basis, "declared_direction")
        projection = cw.adapt_rhea_snapshot(snapshot, observed_analytes=ANALYTES)
        self.assertEqual(projection.direction_records[0].direction, "right-to-left")

    def test_bidirectional_without_declared_chosen_direction_blocks(self):
        def mutate(payload):
            self.first_record(payload)["direction"] = "bidirectional"

        self.assertCode("E-DIRECTION-001", self.loaded_with, mutate)

    def test_bidirectional_with_chosen_direction_resolves_explicitly(self):
        def mutate(payload):
            self.first_record(payload)["direction"] = "bidirectional"
            self.first_record(payload)["chosen_direction"] = "right-to-left"

        snapshot = self.loaded_with(mutate)
        reaction = snapshot.records[0]
        self.assertEqual(reaction.direction, "right-to-left")
        self.assertEqual(reaction.master_direction, "bidirectional")
        self.assertEqual(reaction.direction_basis, "declared_chosen_direction")
        projection = cw.adapt_rhea_snapshot(snapshot, observed_analytes=ANALYTES)
        self.assertEqual(projection.direction_records[0].master_direction, "bidirectional")

    def test_unknown_and_missing_directions_are_rejected(self):
        def unsupported(payload):
            self.first_record(payload)["direction"] = "clockwise"

        def missing(payload):
            self.first_record(payload).pop("direction")

        self.assertCode("E-DIRECTION-001", self.loaded_with, unsupported)
        self.assertCode("E-DIRECTION-001", self.loaded_with, missing)

    def test_optional_role_compartment_and_ec_metadata_is_retained(self):
        def mutate(payload):
            record = self.first_record(payload)
            record["reactants"][0]["role"] = "cofactor"
            record["reactants"][1]["role"] = "substrate"
            record["products"][0]["compartment"] = "cytosol"
            record["compartment"] = "cytosol"
            record["enzymes"][0]["ec_numbers"] = ["EC:2.7.7.64"]

        snapshot = self.loaded_with(mutate)
        reaction = snapshot.records[0]
        self.assertEqual(reaction.reactants[0].role, "cofactor")
        self.assertEqual(reaction.reactants[1].role, "substrate")
        self.assertEqual(reaction.products[0].compartment, "cytosol")
        self.assertEqual(reaction.compartment, "cytosol")
        self.assertEqual(reaction.enzymes[0].ec_numbers, ("EC:2.7.7.64",))
        projection = cw.adapt_rhea_snapshot(snapshot, observed_analytes=ANALYTES)
        self.assertEqual(projection.ec_numbers, ("EC:2.7.7.64",))
        self.assertEqual(projection.compartments, ("cytosol",))
        roles = {
            (item.side, item.chebi_id): item.role
            for item in projection.participant_annotations
            if item.reaction_id == reaction.reaction_id
        }
        self.assertEqual(roles[("reactant", "CHEBI:15378")], "cofactor")
        self.assertEqual(roles[("reactant", "CHEBI:46398")], "substrate")
        self.assertEqual(
            next(
                item for item in projection.participant_annotations
                if item.reaction_id == reaction.reaction_id and item.side == "product"
            ).compartment,
            "cytosol",
        )

    def test_multi_compartment_participant_projection_is_rejected(self):
        def mutate(payload):
            record = self.first_record(payload)
            record["reactants"][0]["compartment"] = "cytosol"
            record["reactants"][1]["compartment"] = "mitochondrial matrix"

        self.assertCode(
            "E-COMPARTMENT-001", cw.adapt_rhea_snapshot,
            self.loaded_with(mutate), observed_analytes=ANALYTES,
        )

    def test_multi_compartment_projection_across_reactions_is_rejected(self):
        def mutate(payload):
            payload["records"][0]["compartment"] = "cytosol"
            payload["records"][1]["compartment"] = "mitochondrial matrix"

        self.assertCode(
            "E-COMPARTMENT-001", cw.adapt_rhea_snapshot,
            self.loaded_with(mutate), observed_analytes=ANALYTES,
        )

    def test_malformed_ec_evidence_is_rejected(self):
        def mutate(payload):
            self.first_record(payload)["enzymes"][0]["ec_numbers"] = ["not-an-ec-number"]

        self.assertCode("E-EVIDENCE-001", self.loaded_with, mutate)

    def test_unknown_participant_role_is_rejected(self):
        def mutate(payload):
            self.first_record(payload)["reactants"][0]["role"] = "inhibitor"

        self.assertCode("E-SCHEMA-001", self.loaded_with, mutate)


if __name__ == "__main__":
    unittest.main()
