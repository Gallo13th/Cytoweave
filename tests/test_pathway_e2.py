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
        self.assertEqual(first.report.conflicts, ())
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
        self.assertBlockingConflict(result, "E-SOURCE-CONFLICT")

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
        self.assertBlockingConflict(result, "E-SOURCE-CONFLICT")

    def test_missing_mapping_wrong_release_and_nonexact_relation_block(self):
        entity_map = mad1_entity_map()
        missing = self.adapt(entity_map=entity_map.updated(entries=entity_map.entries[1:]))
        self.assertBlockingConflict(missing, "E-ENTITY-MAP-001")
        wrong_release = self.adapt(entity_map=entity_map.updated(source_release="97"))
        self.assertBlockingConflict(wrong_release, "E-SOURCE-002")
        nonexact = entity_map.entries[0].updated(relation="related")
        result = self.adapt(entity_map=entity_map.updated(entries=(nonexact,) + entity_map.entries[1:]))
        self.assertBlockingConflict(result, "E-ENTITY-MAP-001")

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

    def test_unmapped_regulation_and_unknown_overlay_state_block(self):
        record = self.plain_record()
        record["regulatedBy"] = [{"stId": "R-HSA-REGULATION"}]
        regulation = self.adapt(self.snapshot_with_records((record,)))
        self.assertBlockingConflict(regulation, "E-CAP-001")

        overlay = mad1_kinetic_overlay()
        ghost_dag = mass_action(
            "binding_rate", {"R-HSA-GHOST": 1}, "k_bind",
            form="power_law", unit="mM/s",
        )
        ghost = self.adapt(overlays=(overlay.updated(rate_dag=ghost_dag),))
        self.assertBlockingConflict(ghost, "E-REF-001")


if __name__ == "__main__":
    unittest.main()
