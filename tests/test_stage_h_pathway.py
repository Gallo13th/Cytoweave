"""Stage H-3b executable HK -> GPI -> PFK pathway slice.

The tests exercise the committed, byte-pinned Stage H-2 fixtures and the H-3a
overlay only; no network access is performed and no committed fixture is
modified.  Every rejection case works on a throw-away copy.
"""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from cytoweave import ContractError
from cytoweave.reaction import state_change_matrix
from cytoweave.stage_h_overlay import (
    BUFFER_PARAMETER_IDS,
    FIXTURE_OVERLAY_DIGEST,
    STAGE_H_EXECUTABLE_REACTIONS,
    STAGE_H_STATE_IDS,
    load_overlay,
)
from cytoweave.stage_h_pathway import (
    STAGE_H_BOUNDARY_SINK_ID,
    STAGE_H_BOUNDARY_SOURCE_ID,
    STAGE_H_CONSERVATION_VECTOR,
    STAGE_H_DEFAULT_INITIAL,
    STAGE_H_DEFAULT_J_GLUCOSE_IN,
    STAGE_H_DEFAULT_K_SINK,
    STAGE_H_DEFAULT_OUTPUT_SLICES,
    STAGE_H_DEFAULT_TIME_SPAN,
    STAGE_H_G4_DECISION,
    STAGE_H_INTERNAL_CHANNEL_IDS,
    STAGE_H_RELEASE,
    STAGE_H_RHEA_RELEASE,
    STAGE_H_SLICE_ID,
    STAGE_H_STATE_IDS,
    StageHStructure,
    build_stage_h_model,
    default_stage_h_fixture_dir,
    load_stage_h_structure,
    run_stage_h_demo,
    stage_h_conservation_certificate,
    stage_h_problem,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "stage_h_human_glycolysis"
OVERLAY_PATH = FIXTURE_DIR / "kinetic_overlay.json"

_STATE_ENTITY_IDS = {
    "Glc": "R-ALL-70113",
    "G6P": "R-ALL-30537",
    "F6P": "R-ALL-29512",
    "F16BP": "R-ALL-30014",
    "ATP": "R-ALL-113592",
    "ADP": "R-ALL-29370",
}
_H_PLUS_ENTITY_ID = "R-ALL-70106"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_contract_code(testcase: unittest.TestCase, code: str, function, *args, **kwargs):
    with testcase.assertRaises(ContractError) as caught:
        function(*args, **kwargs)
    testcase.assertIn(code, {diagnostic.code for diagnostic in caught.exception.report.errors})
    return caught.exception


class StageHFixtureCase(unittest.TestCase):
    """Shared helpers over throw-away copies of the committed fixture."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="stage-h-3b-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.structure = load_stage_h_structure(FIXTURE_DIR)

    def fixture_copy(self, *, drop_overlay: bool = False) -> Path:
        target = self.root / f"fixture-{len(list(self.root.iterdir()))}"
        shutil.copytree(FIXTURE_DIR, target)
        if drop_overlay:
            (target / "kinetic_overlay.json").unlink()
        return target

    def overlay_copy(self, mutate) -> Path:
        payload = json.loads(OVERLAY_PATH.read_text(encoding="utf-8"))
        mutate(payload)
        path = self.root / f"overlay-{len(list(self.root.iterdir()))}.json"
        path.write_text(json.dumps(payload, sort_keys=True, indent=2), encoding="utf-8")
        return path


class StageHStructureTests(StageHFixtureCase):
    def test_structure_loads_from_pinned_digests(self):
        structure = self.structure
        manifest = json.loads((FIXTURE_DIR / "snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(structure.manifest_digest, _sha256(FIXTURE_DIR / "snapshot.json"))
        for name in ("reactome_snapshot.json", "rhea_snapshot.json", "regulation_evidence.json"):
            self.assertEqual(
                structure.source_digests[name], _sha256(FIXTURE_DIR / name),
                f"{name} digest drifted",
            )
            self.assertEqual(structure.source_digests[name], manifest["files"][name]["sha256"])
        self.assertEqual(structure.reactome_release, STAGE_H_RELEASE)
        self.assertEqual(structure.rhea_release, STAGE_H_RHEA_RELEASE)
        self.assertEqual(structure.slice_id, STAGE_H_SLICE_ID)
        self.assertEqual(structure.taxon_id, 9606)
        self.assertEqual(structure.compartment, "cytosol")
        self.assertTrue(structure.structure_ready)
        self.assertTrue(structure.module_ready)
        self.assertEqual(structure.pinned_reactome_record_count, 4)
        self.assertEqual(structure.report.records_read, 3)
        self.assertEqual(len(structure.evidence_only_records), 1)
        self.assertEqual(structure.overlay.digest, FIXTURE_OVERLAY_DIGEST)
        # The structure digest is deterministic across loads.
        self.assertEqual(
            structure.structure_digest,
            load_stage_h_structure(FIXTURE_DIR).structure_digest,
        )

    def test_entity_map_is_exact_and_the_proton_is_buffered_evidence(self):
        structure = self.structure
        self.assertEqual(
            {entry.canonical_id for entry in structure.entity_map.entries},
            {"Glc", "G6P", "F6P", "F16BP", "ATP", "ADP"},
        )
        self.assertTrue(all(entry.relation == "exact" for entry in structure.entity_map.entries))
        self.assertEqual(
            {entry.source_id for entry in structure.entity_map.entries},
            set(_STATE_ENTITY_IDS.values()),
        )
        # AMP and Pi are regulation-only pools: they have no structural
        # participant and therefore no invented Reactome entity mapping.
        self.assertEqual(structure.unmapped_canonical_pools, ("AMP", "Pi"))
        self.assertEqual(dict(structure.buffered_participants), {_H_PLUS_ENTITY_ID: "H+"})
        self.assertNotIn(_H_PLUS_ENTITY_ID, structure.module.model.state_order)
        # The adapter records every buffered occurrence explicitly.
        evidence = structure.report.buffered_participants
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].participant_id, _H_PLUS_ENTITY_ID)
        self.assertEqual(evidence[0].label, "H+")
        self.assertEqual(set(evidence[0].reaction_ids), {"R-HSA-70420", "R-HSA-70467"})
        self.assertEqual(evidence[0].sides, ("output",))
        self.assertEqual(evidence[0].source_versions, ("R-ALL-70106.5",))
        # The reverse-GPI record stays evidence-only and never enters the slice.
        self.assertEqual(
            [item["reaction_id"] for item in structure.evidence_only_records],
            ["R-HSA-70475"],
        )
        self.assertNotIn("R-HSA-70475", structure.module.model.channel_order)

    def test_adapted_structure_module_is_structural_only(self):
        structure = self.structure
        module = structure.module
        self.assertIsNotNone(module)
        self.assertEqual(
            set(module.model.state_order),
            set(_STATE_ENTITY_IDS.values()),
        )
        self.assertEqual(set(module.model.channel_order), set(STAGE_H_INTERNAL_CHANNEL_IDS))
        self.assertNotIn("R-HSA-70475", module.model.channel_order)
        self.assertIs(module.validation["database_kinetics_claimed"], False)
        evidence_only = module.validation["evidence_only_records"]
        self.assertEqual(evidence_only["buffered_participants"], 1)
        self.assertGreater(evidence_only["catalysts"], 0)
        self.assertGreater(evidence_only["regulations"], 0)
        # No channel carries a kinetic overlay claim not declared by the overlay.
        for channel in module.model.channels:
            self.assertEqual(channel.evidence["kinetic_overlay"], structure.overlay.overlay_id)

    def test_rhea_directional_records_are_cross_evidence(self):
        structure = self.structure
        self.assertEqual(structure.rhea_release, "2026_04")
        self.assertEqual(len(structure.rhea_cross_evidence), 3)
        by_reaction = {
            item["reactome_reaction"]: item for item in structure.rhea_cross_evidence
        }
        expected = {
            reaction.reaction_id: reaction.rhea_id for reaction in STAGE_H_EXECUTABLE_REACTIONS
        }
        for reaction_id, rhea_id in expected.items():
            item = by_reaction[reaction_id]
            self.assertEqual(item["rhea_directed"], rhea_id)
            self.assertTrue(item["direction_agrees"])
            self.assertTrue(item["equation_agrees"])
            self.assertEqual(item["rhea_direction"], "left-to-right")
        # The Rhea HK product is anomer-unspecified; it is cross-checked only
        # through the declared non-exact pool equivalence, never as exact identity.
        self.assertIn(
            "CHEBI:61548", by_reaction["R-HSA-70420"]["uses_pool_equivalence_not_exact"],
        )
        self.assertEqual(len(structure.rhea_evidence_only), 1)
        reverse = structure.rhea_evidence_only[0]
        self.assertEqual(reverse["reactome_reaction"], "R-HSA-70475")
        self.assertEqual(reverse["rhea_directed"], "RHEA:11818")
        self.assertEqual(reverse["rhea_direction_relative_to_master"], "reverse")
        self.assertTrue(reverse["evidence_only"])

    def test_regulation_evidence_stays_metadata_only(self):
        structure = self.structure
        self.assertEqual(len(structure.regulation_edges), 4)
        self.assertEqual(
            {edge["reaction_id"] for edge in structure.regulation_edges},
            {"R-HSA-70420", "R-HSA-70467"},
        )
        for edge in structure.regulation_edges:
            self.assertIs(edge["executable_rate_law"], False)
            self.assertEqual(edge["kinetic_parameters"], "absent")
            self.assertEqual(edge["review_status"], "curated_evidence_only_pending_maintainer_review")
        self.assertEqual(structure.regulation_edges[0]["reaction_version"], "R-HSA-70420.7")
        # The overlay may cite these edges only as metadata.
        self.assertEqual(
            set(structure.overlay.provenance["literature_pmids"]),
            {pmid for edge in structure.regulation_edges for pmid in edge["evidence_pmids"]},
        )

    def test_fixture_claim_boundary_keeps_every_gate_closed(self):
        manifest = json.loads((FIXTURE_DIR / "snapshot.json").read_text(encoding="utf-8"))
        self.assertIs(manifest["claim_boundary"]["structure_only"], True)
        for absent in ("kinetics_present", "rates_present", "fluxes_present", "concentrations_present"):
            self.assertIs(manifest["claim_boundary"][absent], False)
        readiness = dict(self.structure.readiness)
        self.assertTrue(readiness["structure_ready"])
        self.assertTrue(readiness["module_ready"])
        self.assertIs(readiness["fit_ready"], False)
        self.assertIs(readiness["identify_ready"], False)
        self.assertEqual(readiness["g4_decision"], "NO_GO")

    def test_tampered_fixture_bytes_are_rejected(self):
        copied = self.fixture_copy()
        reactome_path = copied / "reactome_snapshot.json"
        raw = bytearray(reactome_path.read_bytes())
        raw[-2] = ord(" ") if raw[-2] != ord(" ") else ord("\n")
        reactome_path.write_bytes(bytes(raw))
        _assert_contract_code(self, "E-EVIDENCE-001", load_stage_h_structure, copied)

    def test_missing_overlay_is_rejected(self):
        copied = self.fixture_copy(drop_overlay=True)
        _assert_contract_code(self, "E-OVERLAY-001", load_stage_h_structure, copied)

    def test_unknown_fixture_directory_is_rejected(self):
        _assert_contract_code(
            self, "E-REF-001", load_stage_h_structure, self.root / "does-not-exist",
        )

    def test_default_fixture_directory_is_the_committed_fixture(self):
        self.assertEqual(default_stage_h_fixture_dir(), FIXTURE_DIR)
        demo = run_stage_h_demo()
        self.assertTrue(demo.report.readiness["simulate_ready"])


class StageHModelTests(StageHFixtureCase):
    def test_model_has_exactly_four_mm_states(self):
        model = build_stage_h_model(self.structure, self.structure.overlay)
        self.assertEqual(model.state_order, STAGE_H_STATE_IDS)
        self.assertEqual(len(model.variables), 4)
        self.assertEqual(len(model.entities), 4)
        for variable in model.variables:
            self.assertEqual(variable.unit, "mM")
            self.assertEqual(variable.domain, "nonnegative_real")
            self.assertEqual(variable.role, "state")
        for entity in model.entities:
            self.assertEqual(entity.kind, "small_molecule")
            self.assertEqual(entity.compartment, "cytosol")

    def test_channels_are_hk_gpi_pfk_plus_two_declared_boundaries(self):
        model = build_stage_h_model(self.structure, self.structure.overlay)
        expected_order = STAGE_H_INTERNAL_CHANNEL_IDS + (
            STAGE_H_BOUNDARY_SOURCE_ID,
            STAGE_H_BOUNDARY_SINK_ID,
        )
        self.assertEqual(model.channel_order, expected_order)
        channels = {channel.id: channel for channel in model.channels}
        self.assertEqual(dict(channels["R-HSA-70420"].reactants), {"Glc": 1})
        self.assertEqual(dict(channels["R-HSA-70420"].products), {"G6P": 1})
        self.assertEqual(dict(channels["R-HSA-70471"].reactants), {"G6P": 1})
        self.assertEqual(dict(channels["R-HSA-70471"].products), {"F6P": 1})
        self.assertEqual(dict(channels["R-HSA-70467"].reactants), {"F6P": 1})
        self.assertEqual(dict(channels["R-HSA-70467"].products), {"F16BP": 1})
        source = channels[STAGE_H_BOUNDARY_SOURCE_ID]
        self.assertEqual(dict(source.reactants), {})
        self.assertEqual(dict(source.products), {"Glc": 1})
        sink = channels[STAGE_H_BOUNDARY_SINK_ID]
        self.assertEqual(dict(sink.reactants), {"F16BP": 1})
        self.assertEqual(dict(sink.products), {})
        self.assertTrue(source.evidence["excluded_from_conserved_claim"])
        self.assertTrue(sink.evidence["excluded_from_conserved_claim"])
        parameter_ids = {parameter.id for parameter in model.parameters}
        self.assertIn("j_glucose_in", parameter_ids)
        self.assertIn("k_sink", parameter_ids)
        # No reaction that is absent from the pinned structure is invented.
        self.assertEqual(
            set(model.channel_order) - {STAGE_H_BOUNDARY_SOURCE_ID, STAGE_H_BOUNDARY_SINK_ID},
            set(STAGE_H_INTERNAL_CHANNEL_IDS),
        )

    def test_buffers_appear_only_as_fixed_parameters(self):
        model = build_stage_h_model(self.structure, self.structure.overlay)
        parameter_by_id = {parameter.id: parameter for parameter in model.parameters}
        for parameter_id in BUFFER_PARAMETER_IDS:
            self.assertIn(parameter_id, parameter_by_id)
            self.assertEqual(parameter_by_id[parameter_id].unit, "mM")
            self.assertIs(parameter_by_id[parameter_id].trainable, False)
            self.assertNotIn(parameter_id, model.state_order)
            self.assertNotIn(parameter_id, {variable.id for variable in model.variables})
        problem = stage_h_problem(self.structure, self.structure.overlay, model=model)
        for parameter_id in BUFFER_PARAMETER_IDS:
            self.assertIn(parameter_id, problem.parameter_bindings)
            self.assertEqual(problem.parameter_bindings[parameter_id],
                             self.structure.overlay.parameter(parameter_id).value)
        buffer_closures = {
            closure.parameter_id: closure for closure in self._demo().report.buffer_closures
        }
        self.assertEqual(set(buffer_closures), set(BUFFER_PARAMETER_IDS))
        for closure in buffer_closures.values():
            self.assertIs(closure.fixed, True)
            self.assertIs(closure.dynamic_state, False)
            self.assertEqual(closure.unit, "mM")
            self.assertEqual(closure.approximation_id, "stage-h-buffer-closure")
        self.assertEqual(
            set(buffer_closures["buffer_ATP"].reaction_roles),
            {"R-HSA-70420:reactant", "R-HSA-70467:reactant"},
        )

    def _demo(self):
        demo = getattr(self, "_cached_demo", None)
        if demo is None:
            demo = run_stage_h_demo(fixture_dir=FIXTURE_DIR)
            self._cached_demo = demo
        return demo

    def test_missing_overlay_is_rejected(self):
        _assert_contract_code(self, "E-OVERLAY-001", build_stage_h_model, self.structure, None)

    def test_overlay_with_a_different_digest_is_rejected(self):
        mismatched = replace(self.structure.overlay, version="1.0.1")
        self.assertNotEqual(mismatched.digest, self.structure.overlay_digest)
        _assert_contract_code(self, "E-OVERLAY-001", build_stage_h_model, self.structure, mismatched)

    def test_tampered_overlay_value_is_rejected(self):
        def mutate(payload):
            for parameter in payload["parameters"]:
                if parameter["id"] == "k_HK":
                    parameter["value"] = 0.003

        tampered = load_overlay(self.overlay_copy(mutate))
        self.assertNotEqual(tampered.digest, self.structure.overlay_digest)
        _assert_contract_code(self, "E-OVERLAY-001", build_stage_h_model, self.structure, tampered)
        _assert_contract_code(
            self, "E-OVERLAY-001", run_stage_h_demo,
            fixture_dir=FIXTURE_DIR, overlay_path=self.overlay_copy(mutate),
        )

    def test_incomplete_overlay_coverage_is_rejected(self):
        def mutate(payload):
            payload["reactions"] = [
                reaction for reaction in payload["reactions"]
                if reaction["reaction_id"] != "R-HSA-70471"
            ]

        _assert_contract_code(
            self, "E-OVERLAY-001", load_overlay, self.overlay_copy(mutate),
        )

    def test_duplicate_overlay_coverage_is_rejected(self):
        def mutate(payload):
            payload["reactions"].append(json.loads(json.dumps(payload["reactions"][0])))

        _assert_contract_code(
            self, "E-OVERLAY-001", load_overlay, self.overlay_copy(mutate),
        )

    def test_non_executable_structure_is_rejected(self):
        broken = replace(self.structure, manifest_readiness={"structure_ready": False})
        _assert_contract_code(
            self, "E-EVIDENCE-001", build_stage_h_model, broken, self.structure.overlay,
        )

    def test_problem_declares_initial_state_buffers_time_and_closures(self):
        problem = stage_h_problem(self.structure, self.structure.overlay)
        self.assertEqual(problem.time_span, STAGE_H_DEFAULT_TIME_SPAN)
        self.assertEqual(len(problem.output_grid), STAGE_H_DEFAULT_OUTPUT_SLICES)
        self.assertEqual(problem.output_grid[0], STAGE_H_DEFAULT_TIME_SPAN[0])
        self.assertEqual(problem.output_grid[-1], STAGE_H_DEFAULT_TIME_SPAN[1])
        self.assertEqual(dict(problem.initial.x0), dict(STAGE_H_DEFAULT_INITIAL))
        self.assertEqual(
            [record.id for record in problem.approximations],
            ["stage-h-buffer-closure", "stage-h-boundary-closure"],
        )
        self.assertEqual(problem.context["stage"], "H-3b")
        self.assertIs(problem.context["is_experimental_data"], False)
        self.assertIs(problem.context["real_kinetics_claimed"], False)
        self.assertEqual(problem.context["g4_decision"], "NO_GO")
        self.assertEqual(problem.boundary["source"]["parameter"], "j_glucose_in")
        self.assertEqual(problem.boundary["source"]["unit"], "mM/s")
        self.assertEqual(problem.boundary["sink"]["parameter"], "k_sink")
        self.assertEqual(problem.boundary["sink"]["unit"], "1/s")
        self.assertIs(problem.boundary["declared_values_are_observed_data"], False)
        self.assertEqual(
            problem.parameter_bindings["j_glucose_in"], STAGE_H_DEFAULT_J_GLUCOSE_IN,
        )
        self.assertEqual(problem.parameter_bindings["k_sink"], STAGE_H_DEFAULT_K_SINK)
        self.assertEqual(
            problem.parameter_bindings["buffer_ATP"],
            self.structure.overlay.parameter("buffer_ATP").value,
        )

    def test_declared_overrides_are_explicit(self):
        problem = stage_h_problem(
            self.structure,
            self.structure.overlay,
            initial={"Glc": 2.0, "G6P": 0.2, "F6P": 0.1, "F16BP": 0.0},
            buffer_levels={"buffer_ATP": 2.5},
            time_span=(0.0, 10.0),
            output_grid=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            j_glucose_in=0.01,
            k_sink=0.1,
        )
        self.assertEqual(problem.parameter_bindings["buffer_ATP"], 2.5)
        self.assertEqual(problem.parameter_bindings["j_glucose_in"], 0.01)
        self.assertEqual(problem.parameter_bindings["k_sink"], 0.1)
        self.assertEqual(problem.initial.x0["Glc"], 2.0)
        self.assertEqual(problem.time_span, (0.0, 10.0))
        self.assertEqual(tuple(problem.output_grid), tuple(float(i) for i in range(11)))

    def test_invalid_initial_and_time_grid_are_rejected(self):
        _assert_contract_code(
            self, "E-SCHEMA-001", stage_h_problem, self.structure, self.structure.overlay,
            initial={"Glc": 5.0, "G6P": 0.1, "F6P": 0.05},
        )
        _assert_contract_code(
            self, "E-TIME-001", stage_h_problem, self.structure, self.structure.overlay,
            output_grid=[0.0, 1.0],
        )
        _assert_contract_code(
            self, "E-STATE-001", stage_h_problem, self.structure, self.structure.overlay,
            initial={"Glc": -1.0, "G6P": 0.1, "F6P": 0.05, "F16BP": 0.0},
        )


class StageHExecutionTests(StageHFixtureCase):
    def test_demo_simulates_a_plausible_nonnegative_trajectory(self):
        demo = run_stage_h_demo(fixture_dir=FIXTURE_DIR)
        states = np.asarray(demo.result.states, dtype=float)
        self.assertEqual(states.shape, (STAGE_H_DEFAULT_OUTPUT_SLICES, 4))
        self.assertTrue(np.all(np.isfinite(states)))
        self.assertGreaterEqual(float(states.min()), 0.0)
        final = dict(demo.report.final_state)
        self.assertEqual(set(final), set(STAGE_H_STATE_IDS))
        # Glucose is consumed but never exhausted; intermediates accumulate while
        # the strongly ATP-inhibited PFK step stays slow (declared rate law).
        self.assertGreater(final["Glc"], 0.0)
        self.assertLess(final["Glc"], STAGE_H_DEFAULT_INITIAL["Glc"])
        self.assertGreater(final["G6P"], 0.0)
        self.assertGreater(final["F6P"], STAGE_H_DEFAULT_INITIAL["F6P"])
        self.assertGreaterEqual(final["F16BP"], 0.0)
        fluxes = dict(demo.report.final_fluxes)
        self.assertEqual(set(fluxes), set(demo.report.channel_order))
        for value in fluxes.values():
            self.assertGreaterEqual(value, 0.0)
        self.assertAlmostEqual(fluxes[STAGE_H_BOUNDARY_SOURCE_ID],
                               demo.report.parameter_bindings["j_glucose_in"], places=15)
        self.assertAlmostEqual(
            fluxes[STAGE_H_BOUNDARY_SINK_ID],
            demo.report.parameter_bindings["k_sink"] * final["F16BP"],
            places=15,
        )
        self.assertTrue(all(isinstance(closure.level, float)
                            for closure in demo.report.buffer_closures))

    def test_conservation_certificate_is_exact_and_the_residual_is_within_tolerance(self):
        demo = run_stage_h_demo(fixture_dir=FIXTURE_DIR)
        certificate = demo.conservation
        self.assertEqual(certificate.vector, STAGE_H_CONSERVATION_VECTOR)
        self.assertEqual(certificate.vector, (1, 1, 1, 1))
        self.assertEqual(
            certificate.matrix,
            ((-1, 0, 0), (1, -1, 0), (0, 1, -1), (0, 0, 1)),
        )
        self.assertEqual(certificate.product, (0, 0, 0))
        self.assertIs(certificate.exact, True)
        self.assertEqual(certificate.internal_channel_order, STAGE_H_INTERNAL_CHANNEL_IDS)
        self.assertEqual(
            certificate.boundary_channel_order,
            (STAGE_H_BOUNDARY_SOURCE_ID, STAGE_H_BOUNDARY_SINK_ID),
        )
        self.assertEqual(certificate.buffer_parameter_ids, BUFFER_PARAMETER_IDS)
        # The analytical certificate and the numerical trajectory evidence are
        # both present; the latter is a numerical execution check only.
        self.assertGreater(certificate.numerical_residual_times, 0)
        self.assertLessEqual(
            certificate.numerical_residual_max, certificate.numerical_residual_tolerance,
        )
        self.assertIs(certificate.numerical_residual_passed, True)
        self.assertLessEqual(certificate.rhs_residual_max, certificate.rhs_residual_tolerance)
        self.assertIs(certificate.rhs_residual_passed, True)
        self.assertIs(certificate.boundary_excluded, True)
        self.assertIn("internal reaction matrix", certificate.claim)
        # The certificate is rederived from the model, not copied from the report.
        model = demo.model
        matrix = state_change_matrix(model)
        internal_columns = [model.channel_order.index(item) for item in STAGE_H_INTERNAL_CHANNEL_IDS]
        self.assertTrue(np.array_equal(
            np.asarray(STAGE_H_CONSERVATION_VECTOR, dtype=np.int64) @ matrix[:, internal_columns],
            np.zeros(3, dtype=np.int64),
        ))
        # No closed-system conservation constraint is falsely declared trajec-
        # torically: the only model constraint is the non-negativity check.
        self.assertEqual(
            [constraint.kind for constraint in model.constraints],
            ["positivity"],
        )

    def test_conservation_certificate_function_is_consistent_with_the_run(self):
        demo = run_stage_h_demo(fixture_dir=FIXTURE_DIR)
        certificate = stage_h_conservation_certificate(
            demo.structure, demo.problem, demo.compiled, demo.result,
        )
        self.assertEqual(certificate.matrix, demo.conservation.matrix)
        self.assertEqual(certificate.product, demo.conservation.product)
        self.assertAlmostEqual(
            certificate.numerical_residual_max, demo.conservation.numerical_residual_max,
        )
        self.assertAlmostEqual(
            certificate.rhs_residual_max, demo.conservation.rhs_residual_max,
        )

    def test_demo_replays_deterministically(self):
        first = run_stage_h_demo(fixture_dir=FIXTURE_DIR)
        second = run_stage_h_demo(fixture_dir=FIXTURE_DIR)
        self.assertEqual(first.report.simulation_digest, second.report.simulation_digest)
        self.assertEqual(first.report.model_digest, second.report.model_digest)
        self.assertEqual(first.report.problem_digest, second.report.problem_digest)
        self.assertEqual(first.report.compiled_digest, second.report.compiled_digest)
        self.assertEqual(first.report.structure_digest, second.report.structure_digest)
        np.testing.assert_array_equal(first.result.states, second.result.states)
        self.assertEqual(dict(first.report.final_state), dict(second.report.final_state))
        self.assertEqual(dict(first.report.final_fluxes), dict(second.report.final_fluxes))

    def test_report_declares_state_and_channel_order_with_units(self):
        report = run_stage_h_demo(fixture_dir=FIXTURE_DIR).report
        self.assertEqual(report.state_order, STAGE_H_STATE_IDS)
        self.assertEqual(report.state_units, ("mM", "mM", "mM", "mM"))
        self.assertEqual(
            report.channel_order,
            STAGE_H_INTERNAL_CHANNEL_IDS
            + (STAGE_H_BOUNDARY_SOURCE_ID, STAGE_H_BOUNDARY_SINK_ID),
        )
        self.assertEqual(report.internal_channel_order, STAGE_H_INTERNAL_CHANNEL_IDS)
        self.assertEqual(
            report.boundary_channel_order,
            (STAGE_H_BOUNDARY_SOURCE_ID, STAGE_H_BOUNDARY_SINK_ID),
        )
        self.assertEqual(report.approximation_ids,
                         ("stage-h-buffer-closure", "stage-h-boundary-closure"))
        self.assertEqual(
            [item.kind for item in report.boundary_declarations], ["source", "sink"],
        )
        self.assertEqual(
            report.boundary_declarations[0].parameter_id, "j_glucose_in",
        )
        self.assertEqual(report.boundary_declarations[1].rate_law, "k_sink * F16BP")
        # The overlay declares mM/s rates; only the executable propensity label
        # is projected, and the projection is reported explicitly.
        self.assertEqual(
            {entry["overlay_output_unit"] for entry in report.unit_projection.values()},
            {"mM/s"},
        )
        self.assertEqual(
            {entry["executable_propensity_unit"] for entry in report.unit_projection.values()},
            {"1/s"},
        )

    def test_readiness_keeps_fit_and_identify_closed(self):
        report = run_stage_h_demo(fixture_dir=FIXTURE_DIR).report
        readiness = dict(report.readiness)
        self.assertIs(readiness["simulate_ready"], True)
        self.assertIs(readiness["structure_ready"], True)
        self.assertIs(readiness["module_ready"], True)
        self.assertIs(readiness["fit_ready"], False)
        self.assertIs(readiness["identify_ready"], False)
        self.assertIs(readiness["real_kinetics_claimed"], False)
        self.assertIs(readiness["experimental_data_used"], False)
        self.assertIs(readiness["kinetic_overlay_required"], True)
        self.assertEqual(readiness["g4_decision"], STAGE_H_G4_DECISION)
        self.assertEqual(report.g4_decision, "NO_GO")
        for claim in report.claims:
            lowered = claim.lower()
            self.assertNotIn("measured kinetics", lowered)
            self.assertNotIn("complete glycolysis", lowered)
        disabled = " ".join(report.disabled_claims).lower()
        for expected in ("measured kinetics", "fitted", "real flux", "g4 integration"):
            self.assertIn(expected, disabled)
        # The synthetic overlay is declared as such, not as data.
        self.assertEqual(report.overlay_digest, FIXTURE_OVERLAY_DIGEST)
        self.assertEqual(
            report.structure_evidence["buffered_participants"], {_H_PLUS_ENTITY_ID: "H+"},
        )
        self.assertEqual(
            len(report.structure_evidence["rhea_cross_evidence"]), 3,
        )
        self.assertEqual(report.structure_evidence["pinned_reactome_record_count"], 4)
        self.assertEqual(report.structure_evidence["reactome_records_read"], 3)
        self.assertEqual(report.structure_evidence["reactome_records_evidence_only"], 1)

    def test_numeric_failure_is_rejected_with_a_registered_code(self):
        class _BrokenResult:
            diagnostics = ()

        with mock.patch(
            "cytoweave.stage_h_pathway.simulate",
            return_value=_BrokenResult(),
        ):
            _assert_contract_code(self, "E-NUM-001", run_stage_h_demo, fixture_dir=FIXTURE_DIR)

    def test_initial_override_changes_the_executed_start_state(self):
        demo = run_stage_h_demo(
            fixture_dir=FIXTURE_DIR,
            initial={"Glc": 2.0, "G6P": 0.2, "F6P": 0.1, "F16BP": 0.0},
        )
        self.assertAlmostEqual(float(demo.result.states[0, 0]), 2.0)
        self.assertLess(float(demo.report.final_state["Glc"]), 2.0)
        self.assertIs(demo.report.nonnegative, True)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
