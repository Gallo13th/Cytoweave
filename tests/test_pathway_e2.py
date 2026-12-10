import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import cytoweave as cw
from cytoweave.pathway import ContextProfile, FocusSpec, ModuleSelection
from cytoweave.pathway_e2_examples import (
    MAD1_SNAPSHOT_DIGEST,
    adapt_mad1_example,
    default_mad1_snapshot_path,
    load_mad1_snapshot,
    mad1_entity_map,
    mad1_kinetic_overlay,
)
from cytoweave.pathway_source import adapt_reactome_snapshot, load_reactome_snapshot
from cytoweave.rates import mass_action


class ReactomeAdapterCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def adapt(self, snapshot=None, entity_map=None, overlays=None):
        return adapt_reactome_snapshot(
            load_mad1_snapshot() if snapshot is None else snapshot,
            module_id="mad1_kinetochore_binding",
            module_version="1.0.0",
            entity_map=mad1_entity_map() if entity_map is None else entity_map,
            kinetic_overlays=(mad1_kinetic_overlay(),) if overlays is None else overlays,
            variable_unit="mM",
            owner="mad1_binding_core",
        )

    def snapshot_with_records(self, records, release="98"):
        payload = json.loads(default_mad1_snapshot_path().read_text(encoding="utf-8"))
        payload["source"]["release"] = release
        payload["records"] = records
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        path = self.directory / f"snapshot-{len(list(self.directory.iterdir()))}.json"
        path.write_bytes(raw)
        return load_reactome_snapshot(
            path, expected_release=release, expected_digest=hashlib.sha256(raw).hexdigest(),
        )

    def plain_record(self, snapshot=None):
        source = load_mad1_snapshot() if snapshot is None else snapshot
        return json.loads(cw.canonical_json(source.records[0]))

    def assertBlockingConflict(self, result, code):
        self.assertIsNone(result.module)
        self.assertFalse(result.report.module_ready)
        self.assertIsNone(result.report.module_digest)
        self.assertIn(code, {item.code for item in result.report.blocking_conflicts})

    def assertContractCode(self, code, function, *args, **kwargs):
        with self.assertRaises(cw.ContractError) as caught:
            function(*args, **kwargs)
        self.assertIn(code, {item.code for item in caught.exception.report.errors})


class SnapshotAndValidAdaptationTests(ReactomeAdapterCase):
    def test_snapshot_release_and_byte_digest_are_mandatory(self):
        snapshot = load_mad1_snapshot()
        self.assertEqual(snapshot.release, "98")
        self.assertEqual(snapshot.snapshot_digest, MAD1_SNAPSHOT_DIGEST)
        self.assertEqual(snapshot.records[0]["stIdVersion"], "R-HSA-141409.4")
        self.assertContractCode(
            "E-SOURCE-001", load_reactome_snapshot, default_mad1_snapshot_path(),
            expected_release="98", expected_digest="0" * 64,
        )
        self.assertContractCode(
            "E-SOURCE-002", load_reactome_snapshot, default_mad1_snapshot_path(),
            expected_release="97", expected_digest=MAD1_SNAPSHOT_DIGEST,
        )

    def test_real_structure_adapts_deterministically_to_valid_module(self):
        first = adapt_mad1_example()
        second = adapt_mad1_example()
        self.assertIsNotNone(first.module)
        self.assertTrue(first.report.validation.ok)
        self.assertTrue(first.report.module_ready)
        self.assertTrue(first.report.readiness["assembly_ready"])
        self.assertFalse(first.report.readiness["simulate_ready"])
        # The legacy release-98 snapshot has no explicit ``direction`` field, so
        # the implicit left-to-right projection is retained with a non-blocking
        # E-DIRECTION-001 note; nothing else about the legacy path changes.
        direction_notes = tuple(
            item for item in first.report.conflicts if item.code == "E-DIRECTION-001"
        )
        self.assertEqual(len(direction_notes), 1)
        self.assertFalse(direction_notes[0].blocking)
        self.assertEqual(
            direction_notes[0].resolution,
            "legacy snapshot: implicit left-to-right projection retained",
        )
        self.assertEqual(first.report.blocking_conflicts, ())
        self.assertEqual(first.report.catalyst_evidence, ())
        self.assertEqual(first.report.regulation_evidence, ())
        self.assertEqual(first.report.excluded_records, ())
        self.assertEqual(first.report.records_excluded, 0)
        self.assertEqual(
            first.module.model.channels[0].evidence["direction"], "left-to-right",
        )
        self.assertEqual(
            first.module.model.channels[0].evidence["direction_basis"],
            "legacy_implicit_left_to_right",
        )
        self.assertEqual(first.module.module_digest, second.module.module_digest)
        self.assertEqual(cw.canonical_json(first.module), cw.canonical_json(second.module))
        self.assertEqual(first.report.snapshot_digest, MAD1_SNAPSHOT_DIGEST)
        self.assertEqual(
            first.module.model.state_order,
            ("R-HSA-141433", "R-HSA-141441", "R-HSA-375305"),
        )
        self.assertEqual(first.module.model.channel_order, ("R-HSA-141409",))
        self.assertEqual(first.module.model.constraints, ())
        self.assertEqual(
            [item.kind for item in first.module.model.entities],
            ["protein", "complex", "complex"],
        )
        self.assertEqual(first.module.model.parameters[0].id, "k_bind")
        self.assertTrue(first.module.model.parameters[0].trainable)

    def test_structure_and_kinetic_evidence_stay_separate_in_numeric_core(self):
        result = adapt_mad1_example()
        reaction = result.module.model.channels[0]
        self.assertEqual(reaction.evidence["structure_version"], "R-HSA-141409.4")
        self.assertEqual(reaction.evidence["literature"][0]["pubmed"], 11181178)
        self.assertEqual(
            reaction.evidence["kinetic_evidence"].evidence_level,
            "synthetic_kinetic_assumption",
        )
        self.assertFalse(result.module.validation["database_kinetics_claimed"])
        self.assertEqual(reaction.reactants, {"R-HSA-141433": 1, "R-HSA-375305": 1})
        self.assertEqual(reaction.products, {"R-HSA-141441": 1})
        np.testing.assert_allclose(
            cw.reaction_drift(result.module.model, (2.0, 0.0, 3.0), {"k_bind": 0.1}, 0.0),
            (-0.6, 0.6, -0.6),
            atol=1e-14,
        )

    def test_adapted_module_enters_e1_only_through_pathway_module_spec(self):
        adapted = adapt_mad1_example()
        module = adapted.module
        context = ContextProfile(
            "reactome-e2-synthetic-context",
            {"id": "Homo sapiens"},
            {"id": "synthetic_cell"},
            tissue_ref=cw.unknown_ref("tissue is outside this adapter contract"),
            developmental_stage_ref=cw.unknown_ref("developmental stage is outside this adapter contract"),
            disease_state_ref=cw.unknown_ref("disease state is outside this adapter contract"),
            culture_condition_ref=cw.unknown_ref("culture conditions are outside this adapter contract"),
            evidence_refs=({"id": module.evidence[0].evidence_id},),
        )
        focus = FocusSpec(
            "mad1-binding-response",
            pathway_refs=({"id": module.module_id},),
            dynamic_layers=("ODE",),
            time_regime="transient",
            space_regime="well_mixed",
        )
        plan = cw.plan_assembly(
            modules=(module,), context=context, focus=focus,
            selections=(ModuleSelection(module.module_id, module.module_version),),
        )
        assembled = cw.assemble_pathways(plan)
        self.assertTrue(assembled.report.readiness["model_ready"])
        self.assertFalse(assembled.report.simulate_ready)
        np.testing.assert_allclose(
            cw.reaction_drift(
                assembled.model, (2.0, 0.0, 3.0),
                {"mad1_kinetochore_binding:k_bind": 0.1}, 0.0,
            ),
            (-0.6, 0.6, -0.6),
            atol=1e-14,
        )


class ConflictAndDeduplicationTests(ReactomeAdapterCase):
    def test_exact_duplicate_record_enters_once_without_changing_reaction_semantics(self):
        record = self.plain_record()
        snapshot = self.snapshot_with_records((record, record))
        result = self.adapt(snapshot)
        self.assertIsNotNone(result.module)
        self.assertEqual(result.report.records_read, 2)
        self.assertEqual(result.report.records_adapted, 1)
        self.assertEqual(result.report.exact_duplicate_records, 1)
        self.assertEqual(result.report.blocking_conflicts, ())
        original = adapt_mad1_example().module
        self.assertEqual(result.module.model.state_order, original.model.state_order)
        self.assertEqual(result.module.model.channel_order, original.model.channel_order)
        self.assertEqual(result.module.model.channels[0].rate_dag.digest, original.model.channels[0].rate_dag.digest)
        self.assertNotEqual(result.module.module_digest, original.module_digest)
        self.assertNotEqual(result.report.snapshot_digest, MAD1_SNAPSHOT_DIGEST)

    def test_same_stable_reaction_id_with_different_content_blocks(self):
        first = self.plain_record()
        second = self.plain_record()
        second["stIdVersion"] = "R-HSA-141409.5"
        result = self.adapt(self.snapshot_with_records((first, second)))
        self.assertBlockingConflict(result, "E-SOURCE-003")

    def test_repeated_participant_is_stoichiometry_not_record_deduplication(self):
        record = self.plain_record()
        record["input"].append(dict(record["input"][0]))
        result = self.adapt(self.snapshot_with_records((record,)))
        self.assertIsNotNone(result.module)
        self.assertEqual(result.module.model.channels[0].reactants["R-HSA-141433"], 2)
        self.assertEqual(result.module.model.channel_order, ("R-HSA-141409",))

    def test_missing_kinetics_and_cross_version_overlay_block(self):
        missing = self.adapt(overlays=())
        self.assertBlockingConflict(missing, "E-KINETICS-001")
        wrong_version = self.adapt(overlays=(
            mad1_kinetic_overlay().updated(reaction_version="R-HSA-141409.3"),
        ))
        self.assertBlockingConflict(wrong_version, "E-SOURCE-002")

    def test_conflicting_overlays_cannot_be_selected_by_input_order(self):
        first = mad1_kinetic_overlay()
        second = first.updated(overlay_id="a-different-overlay")
        result = self.adapt(overlays=(first, second))
        self.assertBlockingConflict(result, "E-SOURCE-003")

    def test_missing_mapping_wrong_release_and_nonexact_relation_block(self):
        entity_map = mad1_entity_map()
        missing = self.adapt(entity_map=entity_map.updated(entries=entity_map.entries[1:]))
        self.assertBlockingConflict(missing, "E-SOURCE-004")
        wrong_release = self.adapt(entity_map=entity_map.updated(source_release="97"))
        self.assertBlockingConflict(wrong_release, "E-SOURCE-002")
        nonexact = entity_map.entries[0].updated(relation="related")
        result = self.adapt(entity_map=entity_map.updated(entries=(nonexact,) + entity_map.entries[1:]))
        self.assertBlockingConflict(result, "E-SOURCE-004")

    def test_one_to_many_mapping_is_preserved_and_entry_order_is_irrelevant(self):
        entity_map = mad1_entity_map()
        first = entity_map.entries[0]
        extra = first.updated(canonical_id="example:second-MAD1-identity")
        extended = entity_map.updated(entries=entity_map.entries + (extra,))
        result = self.adapt(entity_map=extended)
        reversed_result = self.adapt(entity_map=extended.updated(entries=tuple(reversed(extended.entries))))
        self.assertIsNotNone(result.module)
        self.assertEqual(result.module.module_digest, reversed_result.module.module_digest)
        self.assertEqual(result.report.entity_map_digest, reversed_result.report.entity_map_digest)
        mad1 = next(item for item in result.module.model.entities if item.id == "R-HSA-141433")
        self.assertEqual(
            mad1.metadata["external_ids"]["canonical"],
            ("example:second-MAD1-identity", "reactome:R-HSA-141433"),
        )

    def test_malformed_regulation_evidence_blocks_and_unknown_overlay_state_blocks(self):
        record = self.plain_record()
        record["regulatedBy"] = [{"stId": "R-HSA-REGULATION"}]
        regulation = self.adapt(self.snapshot_with_records((record,)))
        self.assertBlockingConflict(regulation, "E-EVIDENCE-001")

        overlay = mad1_kinetic_overlay()
        ghost_dag = mass_action(
            "binding_rate", {"R-HSA-GHOST": 1}, "k_bind",
            form="power_law", unit="mM/s",
        )
        ghost = self.adapt(overlays=(overlay.updated(rate_dag=ghost_dag),))
        self.assertBlockingConflict(ghost, "E-REF-001")


class EvidenceOnlyAndExclusionTests(ReactomeAdapterCase):
    """Stage H-1: catalyst/regulation evidence and the excluded-record ledger."""

    def catalyst_activity(self, **changes):
        payload = {
            "dbId": 9000001,
            "displayName": "MAD1L1 catalyst activity",
            "schemaClass": "CatalystActivity",
            "activity": {
                "stId": "GO:0004340", "displayName": "glucokinase activity",
                "schemaClass": "GO_MolecularFunction",
            },
            "physicalEntity": {
                "stId": "R-HSA-141433", "stIdVersion": "R-HSA-141433.1",
                "displayName": "MAD1L1 [cytosol]", "schemaClass": "EntityWithAccessionedSequence",
            },
            "activeUnit": [{"stId": "R-HSA-141433", "stIdVersion": "R-HSA-141433.1"}],
            "literatureReference": [{"pubMedIdentifier": 11181178, "title": "Mad1 evidence"}],
        }
        payload.update(changes)
        return payload

    def regulation(self, schema_class="PositiveRegulation", **changes):
        payload = {
            "dbId": 9000002,
            "displayName": "MAD1 regulation",
            "schemaClass": schema_class,
            "regulationType": "positive" if schema_class == "PositiveRegulation" else "negative",
            "regulator": {
                "stId": "R-HSA-141441", "stIdVersion": "R-HSA-141441.2",
                "displayName": "Mad1:kinetochore complex [cytosol]", "schemaClass": "Complex",
            },
            "regulatedEntity": {"stId": "R-HSA-141409"},
            "mechanism": "binding",
            "literatureReference": [{"pubMedIdentifier": 11181178, "title": "Mad1 evidence"}],
        }
        payload.update(changes)
        return payload

    def excluded_clone(self, suffix, **changes):
        record = self.plain_record()
        record["stId"] = f"R-HSA-90000{suffix}"
        record["stIdVersion"] = f"R-HSA-90000{suffix}.1"
        record["displayName"] = f"excluded synthetic event {suffix}"
        record.update(changes)
        return record

    def test_catalyst_and_regulation_are_evidence_only_and_never_rate_laws(self):
        record = self.plain_record()
        record["catalystActivity"] = [self.catalyst_activity()]
        record["regulatedBy"] = [self.regulation()]
        result = self.adapt(self.snapshot_with_records((record,)))
        self.assertIsNotNone(result.module)
        self.assertTrue(result.report.module_ready)

        catalyst = result.report.catalyst_evidence
        self.assertEqual(len(catalyst), 1)
        self.assertEqual(catalyst[0].catalyst_id, "R-HSA-141433")
        self.assertEqual(catalyst[0].catalyst_version, "R-HSA-141433.1")
        self.assertEqual(catalyst[0].activity_id, "GO:0004340")
        self.assertTrue(catalyst[0].evidence_only)
        self.assertEqual(catalyst[0].source_path, "/records/R-HSA-141409/catalystActivity/0")

        regulation = result.report.regulation_evidence
        self.assertEqual(len(regulation), 1)
        self.assertEqual(regulation[0].reaction_id, "R-HSA-141409")
        self.assertEqual(regulation[0].regulator_id, "R-HSA-141441")
        self.assertEqual(regulation[0].polarity, "positive")
        self.assertEqual(regulation[0].mechanism, "binding")
        self.assertTrue(regulation[0].evidence_only)

        regulation_notes = tuple(
            item for item in result.report.conflicts if item.code == "E-REGULATION-001"
        )
        self.assertEqual(len(regulation_notes), 1)
        self.assertFalse(regulation_notes[0].blocking)
        self.assertEqual(
            regulation_notes[0].resolution,
            "evidence_only_external_kinetic_overlay_required",
        )
        channel = result.module.model.channels[0]
        self.assertEqual(channel.evidence["catalysts"], ("R-HSA-141433",))
        self.assertEqual(channel.evidence["regulated_by"], ("R-HSA-141441",))
        # No parameter/rate is derived from the regulation or catalyst record.
        self.assertEqual([item.id for item in result.module.model.parameters], ["k_bind"])
        self.assertEqual(
            channel.rate_dag.digest,
            adapt_mad1_example().module.model.channels[0].rate_dag.digest,
        )

    def test_negative_regulation_polarity_is_preserved_as_evidence(self):
        record = self.plain_record()
        record["regulatedBy"] = [self.regulation(schema_class="NegativeRegulation")]
        result = self.adapt(self.snapshot_with_records((record,)))
        self.assertIsNotNone(result.module)
        self.assertEqual(result.report.regulation_evidence[0].polarity, "negative")

    def test_incomplete_evidence_provenance_blocks(self):
        record = self.plain_record()
        record["catalystActivity"] = [{
            "schemaClass": "CatalystActivity",
            "physicalEntity": {"stId": "R-HSA-141433"},
        }]
        self.assertBlockingConflict(
            self.adapt(self.snapshot_with_records((record,))), "E-EVIDENCE-001",
        )
        record = self.plain_record()
        record["regulatedBy"] = [{"dbId": 1, "schemaClass": "PositiveRegulation"}]
        self.assertBlockingConflict(
            self.adapt(self.snapshot_with_records((record,))), "E-EVIDENCE-001",
        )

    def test_regulation_targeting_another_reaction_blocks(self):
        record = self.plain_record()
        record["regulatedBy"] = [
            self.regulation(regulatedEntity={"stId": "R-HSA-OTHER-REACTION"}),
        ]
        self.assertBlockingConflict(
            self.adapt(self.snapshot_with_records((record,))), "E-REGULATION-001",
        )

    def test_disease_inferred_black_box_and_transport_records_are_ledgered(self):
        normal = self.plain_record()
        records = (
            normal,
            self.excluded_clone(1, isInDisease=True),
            self.excluded_clone(2, isInferred=True),
            self.excluded_clone(3, schemaClass="BlackBoxEvent", category="omitted"),
            self.excluded_clone(4, category="transport"),
        )
        result = self.adapt(self.snapshot_with_records(records))
        self.assertIsNotNone(result.module)
        self.assertTrue(result.report.module_ready)
        self.assertEqual(result.report.records_read, 5)
        self.assertEqual(result.report.records_adapted, 1)
        self.assertEqual(result.report.records_excluded, 4)
        self.assertEqual(
            tuple(item.record_id for item in result.report.excluded_records),
            ("R-HSA-900001", "R-HSA-900002", "R-HSA-900003", "R-HSA-900004"),
        )
        self.assertEqual(
            tuple(item.reason_code for item in result.report.excluded_records),
            ("disease_annotation", "inferred_annotation", "black_box_event", "transport_event"),
        )
        self.assertTrue(all(item.evidence_only for item in result.report.excluded_records))
        evidence = result.module.evidence[0]
        self.assertEqual(
            evidence.metadata["excluded_records"],
            tuple(
                {"record": item.record_id, "reason": item.reason_code}
                for item in result.report.excluded_records
            ),
        )

    def test_excluded_record_cannot_be_forced_into_the_executable_structure(self):
        normal = self.plain_record()
        disease = self.excluded_clone(1, isInDisease=True)
        overlay = mad1_kinetic_overlay().updated(reaction_id=disease["stId"])
        result = self.adapt(
            self.snapshot_with_records((normal, disease)),
            overlays=(mad1_kinetic_overlay(), overlay),
        )
        self.assertBlockingConflict(result, "E-CAP-001")

    def test_non_normal_category_is_excluded_only_with_a_reason(self):
        normal = self.plain_record()
        uncertain = self.excluded_clone(1, category="uncertain")
        result = self.adapt(self.snapshot_with_records((normal, uncertain)))
        self.assertIsNotNone(result.module)
        self.assertEqual(result.report.excluded_records[0].reason_code, "non_normal_category")


class DirectionCompartmentAndStoichiometryTests(ReactomeAdapterCase):
    """Stage H-1: explicit direction, compartment and stoichiometry gates."""

    def test_explicit_left_to_right_direction_removes_the_legacy_note(self):
        record = self.plain_record()
        record["direction"] = "left-to-right"
        result = self.adapt(self.snapshot_with_records((record,)))
        self.assertIsNotNone(result.module)
        self.assertEqual(result.report.conflicts, ())
        channel = result.module.model.channels[0]
        self.assertEqual(channel.evidence["direction"], "left-to-right")
        self.assertEqual(channel.evidence["direction_basis"], "explicit_source_field")

    def test_explicit_right_to_left_swaps_projected_sides(self):
        record = self.plain_record()
        record["direction"] = "right-to-left"
        result = self.adapt(self.snapshot_with_records((record,)))
        self.assertIsNotNone(result.module)
        self.assertEqual(result.report.blocking_conflicts, ())
        channel = result.module.model.channels[0]
        self.assertEqual(channel.reactants, {"R-HSA-141441": 1})
        self.assertEqual(channel.products, {"R-HSA-141433": 1, "R-HSA-375305": 1})
        self.assertEqual(channel.evidence["direction"], "right-to-left")

    def test_unsupported_direction_blocks(self):
        record = self.plain_record()
        record["direction"] = "reversible"
        self.assertBlockingConflict(
            self.adapt(self.snapshot_with_records((record,))), "E-DIRECTION-001",
        )

    def test_multi_compartment_participant_projection_blocks(self):
        record = self.plain_record()
        record["input"][0]["compartment"] = [{"displayName": "cytosol"}]
        record["input"][1]["compartment"] = [{"displayName": "plasma membrane"}]
        self.assertBlockingConflict(
            self.adapt(self.snapshot_with_records((record,))), "E-COMPARTMENT-001",
        )

    def test_participant_compartment_mismatch_with_reaction_blocks(self):
        record = self.plain_record()
        record["input"][0]["compartment"] = [{"displayName": "plasma membrane"}]
        self.assertBlockingConflict(
            self.adapt(self.snapshot_with_records((record,))), "E-COMPARTMENT-001",
        )

    def test_reaction_with_two_compartments_blocks(self):
        record = self.plain_record()
        record["compartment"].append({"displayName": "plasma membrane"})
        self.assertBlockingConflict(
            self.adapt(self.snapshot_with_records((record,))), "E-COMPARTMENT-001",
        )

    def test_explicit_integer_stoichiometry_is_honoured(self):
        record = self.plain_record()
        record["input"][0]["stoichiometry"] = 2
        result = self.adapt(self.snapshot_with_records((record,)))
        self.assertIsNotNone(result.module)
        self.assertEqual(result.module.model.channels[0].reactants["R-HSA-141433"], 2)

    def test_malformed_stoichiometry_blocks(self):
        for malformed in (0, -1, 1.5, "2", True):
            with self.subTest(stoichiometry=malformed):
                record = self.plain_record()
                record["input"][0]["stoichiometry"] = malformed
                self.assertBlockingConflict(
                    self.adapt(self.snapshot_with_records((record,))), "E-STOICH-001",
                )



class BufferedParticipantExtensionTests(ReactomeAdapterCase):
    """Additive H-3b ``buffered_participants`` declaration of the E2 adapter."""

    H_PLUS_ID = "R-ALL-999999"
    H_PLUS_VERSION = "R-ALL-999999.1"

    def record_with_proton(self, snapshot=None):
        record = self.plain_record(snapshot)
        record["output"].append({
            "schemaClass": "SimpleEntity",
            "className": "SmallMolecule",
            "displayName": "H+ [cytosol]",
            "name": "H+",
            "stId": self.H_PLUS_ID,
            "stIdVersion": self.H_PLUS_VERSION,
        })
        return record

    def snapshot_with_proton(self):
        return self.snapshot_with_records((self.record_with_proton(),))

    def adapt_buffered(self, buffered, snapshot=None):
        return adapt_reactome_snapshot(
            self.snapshot_with_proton() if snapshot is None else snapshot,
            module_id="mad1_kinetochore_binding",
            module_version="1.0.0",
            entity_map=mad1_entity_map(),
            kinetic_overlays=(mad1_kinetic_overlay(),),
            variable_unit="mM",
            owner="mad1_binding_core",
            buffered_participants=buffered,
        )

    def test_empty_default_preserves_the_previous_adaptation(self):
        default = self.adapt()
        explicit_empty = adapt_reactome_snapshot(
            load_mad1_snapshot(),
            module_id="mad1_kinetochore_binding",
            module_version="1.0.0",
            entity_map=mad1_entity_map(),
            kinetic_overlays=(mad1_kinetic_overlay(),),
            variable_unit="mM",
            owner="mad1_binding_core",
            buffered_participants={},
        )
        self.assertIsNotNone(default.module)
        self.assertEqual(default.report.buffered_participants, ())
        self.assertEqual(default.module.module_digest, explicit_empty.module.module_digest)
        self.assertEqual(
            cw.canonical_json(default.report), cw.canonical_json(explicit_empty.report),
        )

    def test_declared_buffered_participant_needs_no_entity_map_and_is_recorded(self):
        result = self.adapt_buffered({self.H_PLUS_ID: "H+"})
        self.assertIsNotNone(result.module)
        self.assertEqual(result.report.blocking_conflicts, ())
        model = result.module.model
        # The buffered participant is neither an entity nor a dynamic variable.
        self.assertNotIn(self.H_PLUS_ID, model.state_order)
        self.assertNotIn(self.H_PLUS_ID, {entity.id for entity in model.entities})
        self.assertNotIn(self.H_PLUS_ID, {variable.id for variable in model.variables})
        # It is stripped from the projected stoichiometry, not from the ledger.
        self.assertEqual(model.channels[0].products, {"R-HSA-141441": 1})
        evidence = result.report.buffered_participants
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].participant_id, self.H_PLUS_ID)
        self.assertEqual(evidence[0].label, "H+")
        self.assertEqual(evidence[0].reaction_ids, ("R-HSA-141409",))
        self.assertEqual(evidence[0].sides, ("output",))
        self.assertEqual(evidence[0].source_versions, (self.H_PLUS_VERSION,))
        self.assertTrue(evidence[0].evidence_only)
        # The module evidence repeats the explicit closure decision.
        metadata = result.module.evidence[0].metadata
        self.assertEqual(
            metadata["buffered_participants"][0]["participant"], self.H_PLUS_ID,
        )
        self.assertEqual(
            result.module.validation["evidence_only_records"]["buffered_participants"], 1,
        )
        # The un-buffered projection still fails on the missing exact map entry.
        without = self.adapt_buffered({}, self.snapshot_with_proton())
        self.assertIsNone(without.module)
        self.assertIn(
            "E-SOURCE-004",
            {item.code for item in without.report.blocking_conflicts},
        )

    def test_buffered_id_absent_from_records_is_a_bad_reference(self):
        result = self.adapt_buffered({"R-ALL-000000": "unknown"})
        self.assertIsNone(result.module)
        self.assertIn(
            "E-REF-001",
            {item.code for item in result.report.blocking_conflicts},
        )

    def test_malformed_buffered_declaration_is_rejected(self):
        self.assertContractCode(
            "E-SCHEMA-001", self.adapt_buffered, ["not", "a", "mapping"],
        )
        self.assertContractCode(
            "E-SCHEMA-001", self.adapt_buffered, {self.H_PLUS_ID: ""},
        )


if __name__ == "__main__":
    unittest.main()
