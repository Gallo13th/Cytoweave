"""Focused tests for the Stage G1 auditable structural manifest.

The tests pin the structure-only boundary (no observation fixture is read and
no fit/rate inference surface exists), the pinned Rhea/UniProt provenance, the
independent stoichiometry recomputation, the five explicit buffered cofactors,
the declared synthetic kinetic overlays, the assembled digests and the
tamper-evident verifier.  No test asserts a biological rate, flux, parameter
estimate or absolute concentration.
"""

from __future__ import annotations

from dataclasses import replace
import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import cytoweave as cw
from cytoweave import stage_g_rhea as g1
from cytoweave import stage_g1_manifest as manifest_module
from cytoweave.errors import TestStatus
from cytoweave.specs import stable_digest


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "rhea_dme_metabolite_pathways"
SNAPSHOT = FIXTURE / "snapshot.json"
SNAPSHOT_DIGEST = hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()
STATE_ORDER = ("UMP", "UDP", "UTP", "UDP_glucose")


def contract_codes(error: cw.ContractError) -> set[str]:
    return {item.code for item in error.report.errors}


def verified_payload(manifest: manifest_module.RealPathwayManifest) -> dict:
    """Return a plain payload with a digest that matches its edited content."""

    payload = manifest.to_payload()
    payload["manifest_digest"] = stable_digest(payload)
    return payload


def rehash(payload: dict) -> dict:
    """Recompute the payload digest after a deliberate edit."""

    payload = copy.deepcopy(payload)
    payload.pop("manifest_digest", None)
    payload["manifest_digest"] = stable_digest(payload)
    return payload


class ManifestTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = manifest_module.build_stage_g1_manifest()
        cls.payload = cls.manifest.to_payload()

    def assertContractCode(self, code, function, *args, **kwargs):
        with self.assertRaises(cw.ContractError) as caught:
            function(*args, **kwargs)
        self.assertIn(code, contract_codes(caught.exception))
        return caught.exception

    def assertVerifyError(self, payload, code, *, path_prefix=""):
        report = manifest_module.verify_stage_g1_manifest(payload)
        self.assertFalse(report.ok)
        matching = [
            item for item in report.errors
            if item.code == code and item.path.startswith(path_prefix)
        ]
        self.assertTrue(matching, (code, path_prefix, [item.path for item in report.errors]))
        return report


class StructureOnlyBoundaryTests(ManifestTestCase):
    def test_default_manifest_is_structure_only(self):
        manifest = self.manifest
        self.assertTrue(manifest.valid)
        self.assertEqual(manifest.schema, manifest_module.MANIFEST_SCHEMA)
        self.assertEqual(manifest.manifest_id, manifest_module.MANIFEST_ID)
        self.assertEqual(manifest.manifest_version, manifest_module.MANIFEST_VERSION)
        self.assertEqual(set(manifest.to_payload()), set(manifest_module.MANIFEST_SECTIONS))
        # There is deliberately no observation/data section in the manifest.
        payload = manifest.to_payload()
        self.assertNotIn("observation_panel", payload)
        self.assertNotIn("observations", payload)
        self.assertEqual(manifest.claims["data_stage"], "STRUCTURE_ONLY")
        self.assertFalse(manifest.claims["fit_opened"])
        self.assertFalse(manifest.claims["rates_inferred"])
        for flag in manifest_module.REQUIRED_FALSE_GATES:
            self.assertIs(manifest.readiness[flag], False, flag)
        self.assertIs(manifest.readiness["synthetic_ode_executed"], False)
        self.assertIs(manifest.readiness["trajectory_conservation_demonstrated"], False)
        for flag in manifest_module.REQUIRED_TRUE_GATES:
            self.assertIs(manifest.readiness[flag], True, flag)
        self.assertFalse(manifest.to_payload()["structure"]["handoff"]["observations_bound"])

    def test_module_has_no_data_or_fitting_imports(self):
        source = Path(manifest_module.__file__).read_text(encoding="utf-8")
        import_lines = [
            line.strip() for line in source.splitlines()
            if line.startswith(("from .", "from cytoweave", "import "))
        ]
        forbidden = ("intensity", "observation", "inference", "fit", "optimize", "plos", "scipy")
        for line in import_lines:
            for word in forbidden:
                self.assertNotIn(
                    word, line.lower(),
                    f"structure manifest must not import a data/fit surface: {line}",
                )

    def test_check_vocabulary_and_blocking_statuses(self):
        manifest = self.manifest
        self.assertEqual(
            {item.check_id for item in manifest.checks},
            set(manifest_module.MANIFEST_CHECK_IDS),
        )
        self.assertEqual(len(manifest.checks), len(manifest_module.MANIFEST_CHECK_IDS))
        non_blocking = {item.check_id for item in manifest.checks if not item.blocking}
        self.assertEqual(
            non_blocking,
            {
                "STRUCT-ENZYME-REVIEW",
                "CLAIM-REAL-KINETICS-NOT-VALIDATED",
                "CLAIM-ABSOLUTE-CONCENTRATION-NOT-VALIDATED",
                "EXEC-SYNTHETIC-ODE",
            },
        )
        for item in manifest.checks:
            if item.blocking:
                self.assertIs(item.status, TestStatus.PASS, item.check_id)
            else:
                self.assertIs(item.status, TestStatus.NOT_TESTABLE, item.check_id)
        self.assertEqual(manifest.blocking_failures, ())

    def test_manifest_is_deterministic_and_roundtrips(self):
        replay = manifest_module.build_stage_g1_manifest()
        self.assertEqual(replay.digest, self.manifest.digest)
        self.assertEqual(replay.to_json(), self.manifest.to_json())
        self.assertEqual(self.manifest.digest, stable_digest(self.manifest.to_payload()))
        self.assertNotIn("manifest_digest", self.manifest.to_payload())
        self.assertEqual(self.manifest.to_dict()["manifest_digest"], self.manifest.digest)

        report = manifest_module.verify_stage_g1_manifest(self.manifest)
        self.assertTrue(report.ok, [item.code for item in report.errors])
        self.assertTrue(manifest_module.verify_stage_g1_manifest(self.manifest.to_dict()).ok)
        json_roundtrip = json.loads(self.manifest.to_json())
        self.assertTrue(manifest_module.verify_stage_g1_manifest(json_roundtrip).ok)

    def test_export_is_atomic_and_reverifiable(self):
        with tempfile.TemporaryDirectory(prefix="g1-manifest-") as temporary:
            target = Path(temporary) / "nested" / "manifest.json"
            exported = manifest_module.export_stage_g1_manifest(target)
            self.assertTrue(target.is_file())
            self.assertFalse(target.with_name(target.name + ".tmp").exists())
            loaded = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(loaded["manifest_digest"], exported.digest)
            self.assertTrue(manifest_module.verify_stage_g1_manifest(loaded).ok)
            self.assertTrue(target.read_text(encoding="utf-8").endswith("\n"))

    def test_invalid_manifest_object_cannot_assert_or_write(self):
        failed_check = replace(self.manifest.checks[0], status=TestStatus.FAIL)
        broken = replace(self.manifest, checks=(failed_check,) + self.manifest.checks[1:])
        self.assertFalse(broken.valid)
        self.assertEqual(broken.blocking_failures, (failed_check,))
        with self.assertRaises(cw.ContractError):
            broken.assert_valid()
        with tempfile.TemporaryDirectory(prefix="g1-broken-") as temporary:
            with self.assertRaises(cw.ContractError):
                broken.write(Path(temporary) / "broken.json")
            self.assertFalse((Path(temporary) / "broken.json").exists())


class SourceProvenanceTests(ManifestTestCase):
    def test_source_pins_release_licence_and_raw_documents(self):
        source = self.manifest.source
        rhea = source["rhea"]
        self.assertEqual(rhea["schema"], "cytoweave.rhea.snapshot/v1")
        self.assertEqual(rhea["release"], g1.G1_RELEASE)
        self.assertEqual(rhea["uniprot_release"], g1.G1_RELEASE)
        self.assertEqual(rhea["license"], "CC BY 4.0")
        self.assertEqual(set(rhea["license_urls"]), {"Rhea", "UniProt"})
        for url in rhea["license_urls"].values():
            self.assertTrue(url.startswith("https://"))
        self.assertIn("structure", rhea["scope"].lower())
        self.assertEqual(source["snapshot"]["sha256"], g1.G1_SNAPSHOT_DIGEST)
        self.assertEqual(source["snapshot"]["sha256"], SNAPSHOT_DIGEST)
        self.assertEqual(
            source["snapshot"]["file"],
            "tests/fixtures/rhea_dme_metabolite_pathways/snapshot.json",
        )
        documents = source["snapshot"]["source_documents"]
        self.assertEqual(len(documents), 6)
        for document in documents:
            self.assertTrue(document["url"].startswith("https://"))
            self.assertRegex(document["sha256"], r"^[0-9a-f]{64}$")
            actual = hashlib.sha256(
                (FIXTURE / "source" / document["name"]).read_bytes()
            ).hexdigest()
            self.assertEqual(actual, document["sha256"])

    def test_entity_map_is_versioned_and_matches_projection(self):
        source = self.manifest.source
        entity_map = source["entity_map"]
        self.assertEqual(entity_map["source"], "Rhea")
        self.assertTrue(entity_map["map_version"])
        self.assertEqual(entity_map["source_release"], g1.G1_RELEASE)
        self.assertEqual(entity_map["map_digest"], g1.load_g1_rhea_projection().map_digest)
        self.assertEqual(len(entity_map["entries"]), 4)
        for entry in entity_map["entries"]:
            self.assertEqual(entry["relation"], "exact")
            self.assertTrue(entry["evidence"])
        self.assertEqual(
            {entry["chebi_id"] for entry in entity_map["entries"]},
            set(manifest_module.EXPECTED_STATE_CHEBI.values()),
        )

    def test_snapshot_byte_tamper_blocks_manifest(self):
        with tempfile.TemporaryDirectory(prefix="g1-rhea-tamper-") as temporary:
            target = Path(temporary) / FIXTURE.name
            shutil.copytree(FIXTURE, target)
            changed = target / "snapshot.json"
            changed.write_bytes(changed.read_bytes() + b"\n")
            self.assertContractCode(
                "E-SOURCE-001",
                manifest_module.build_stage_g1_manifest,
                snapshot_path=changed,
            )

    def test_raw_source_document_tamper_blocks_manifest(self):
        with tempfile.TemporaryDirectory(prefix="g1-rhea-source-") as temporary:
            target = Path(temporary) / FIXTURE.name
            shutil.copytree(FIXTURE, target)
            document = target / "source" / "rhea_participants.json"
            document.write_bytes(document.read_bytes() + b"\n")
            self.assertContractCode(
                "E-SOURCE-001",
                manifest_module.build_stage_g1_manifest,
                snapshot_path=target / "snapshot.json",
            )

    def test_provenance_chain_records_every_stage_digest(self):
        steps = {item.step: item for item in self.manifest.provenance}
        self.assertEqual(len(steps), 10)
        self.assertEqual(steps["pin_rhea_snapshot"].output_digest, g1.G1_SNAPSHOT_DIGEST)
        projection = g1.load_g1_rhea_projection()
        slice_ = g1.g1_assembly(projection)
        self.assertEqual(steps["adapt_rhea_projection"].output_digest, projection.projection_digest)
        self.assertEqual(steps["declare_entity_map"].output_digest, projection.map_digest)
        self.assertEqual(steps["plan_assembly"].output_digest, slice_.plan_digest)
        self.assertEqual(steps["assemble_model"].output_digest, slice_.model_digest)
        problem = g1.g1_problem(slice_, rate_bindings=g1.declared_rate_bindings(slice_))
        self.assertEqual(steps["bind_problem"].output_digest, problem.problem_digest)
        for step in self.manifest.provenance:
            self.assertRegex(step.output_digest, r"^[0-9a-f]{64}$")
            if step.input_digest is not None:
                self.assertRegex(step.input_digest, r"^[0-9a-f]{64}$")


class StructureTests(ManifestTestCase):
    def test_reactions_keep_rhea_and_uniprot_evidence(self):
        structure = self.payload["structure"]
        reactions = structure["reactions"]
        self.assertEqual(
            tuple(item["reaction_id"] for item in reactions),
            manifest_module.EXPECTED_REACTION_IDS,
        )
        expected_enzymes = {
            "RHEA:19890": ("Q9VSW2", "Ugp", "RHEA:19889"),
            "RHEA:24401": ("Q9VBI2", "Cmpk", "RHEA:24400"),
            "RHEA:25099": ("Q9VY27", "nmdyn-D6", "RHEA:25098"),
        }
        for reaction in reactions:
            self.assertEqual(reaction["direction"], "left-to-right")
            self.assertTrue(reaction["equation"])
            self.assertTrue(reaction["source_url"].startswith("https://"))
            self.assertEqual(len(reaction["enzymes"]), 1)
            enzyme = reaction["enzymes"][0]
            accession, gene, master_id = expected_enzymes[reaction["reaction_id"]]
            self.assertEqual(enzyme["accession"], accession)
            self.assertEqual(enzyme["gene"], gene)
            self.assertEqual(enzyme["catalyzed_reaction_id"], master_id)
            self.assertEqual(enzyme["taxon_id"], manifest_module.EXPECTED_TAXON_ID)
            self.assertEqual(enzyme["organism"], manifest_module.EXPECTED_ORGANISM)
            self.assertIn("unreviewed", enzyme["review_status"])
            self.assertTrue(enzyme["evidence_codes"])

    def test_mapped_and_unmapped_panel_is_explicit(self):
        structure = self.payload["structure"]
        self.assertEqual(set(structure["mapped_analytes"]), set(structure["dynamic_state_by_analyte"]))
        self.assertEqual(len(structure["mapped_analytes"]), 4)
        self.assertEqual(len(structure["unmapped_analytes"]), 4)
        self.assertEqual(
            set(structure["mapped_analytes"]) | set(structure["unmapped_analytes"]),
            set(structure["observed_analytes"]),
        )
        self.assertFalse(
            set(structure["mapped_analytes"]) & set(structure["unmapped_analytes"])
        )
        self.assertEqual(structure["chebi_by_state"], dict(manifest_module.EXPECTED_STATE_CHEBI))
        self.assertEqual(
            structure["dynamic_state_by_analyte"],
            {"UMP": "UMP", "UDP": "UDP", "UTP": "UTP", "UDP- glucose": "UDP_glucose"},
        )
        handoff = structure["handoff"]
        self.assertEqual(handoff["data_stage"], "NOT_INCLUDED_BY_THIS_MANIFEST")
        self.assertFalse(handoff["observations_bound"])
        self.assertIn("never silently dropped", handoff["unmapped_policy"])

    def test_independent_stoichiometry_matches_g1_and_conserves(self):
        stoichiometry = self.payload["structure"]["stoichiometry"]
        self.assertEqual(stoichiometry["states"], list(STATE_ORDER))
        # Columns follow the pinned reaction order:
        # RHEA:19890 (UTP -> UDP-glucose), RHEA:24401 (UMP -> UDP), RHEA:25099 (UDP -> UTP).
        self.assertEqual(stoichiometry["S"], [
            [0.0, -1.0, 0.0],
            [0.0, 1.0, -1.0],
            [-1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ])
        self.assertEqual(stoichiometry["C"], [[1.0, 1.0, 1.0, 1.0]])
        self.assertEqual(stoichiometry["C_times_S"], [[0.0, 0.0, 0.0]])
        slice_ = g1.g1_assembly(g1.load_g1_rhea_projection())
        assembled = cw.state_change_matrix(slice_.model)
        for row, state_id in enumerate(STATE_ORDER):
            for column in range(len(stoichiometry["reactions"])):
                self.assertEqual(float(assembled[row, column]), stoichiometry["S"][row][column])
        conservation = self.payload["conservation"]
        self.assertTrue(conservation["certificate_verified"])
        self.assertEqual(conservation["structural_max"], 0.0)
        self.assertEqual(conservation["tolerance"], dict(g1.G1_CONSERVATION_TOLERANCE))
        self.assertEqual(conservation["preregistered_max_drift"], g1.G1_CONSERVATION_MAX_DRIFT)

    def test_context_keeps_unknowns_instead_of_guessing(self):
        context = self.payload["structure"]["context"]
        self.assertEqual(context["organism_ref"]["id"], f"taxon:{manifest_module.EXPECTED_TAXON_ID}")
        self.assertEqual(context["compartments"], [{"id": "cytosol"}])
        self.assertEqual(
            set(context["unknowns"]),
            {"cell_type_ref", "tissue_ref", "developmental_stage_ref", "disease_state_ref", "culture_condition_ref"},
        )
        for reference in context["unknowns"].values():
            self.assertEqual(reference["status"], "unknown")
            self.assertTrue(reference["reason"])
        self.assertEqual(self.payload["claims"]["declared"], list(g1.G1_DECLARED_CLAIMS))
        self.assertEqual(self.payload["claims"]["disabled"], list(g1.G1_DISABLED_CLAIMS))
        for claim in manifest_module.REQUIRED_DISABLED_CLAIMS:
            self.assertIn(claim, self.payload["claims"]["disabled"])


class BufferTests(ManifestTestCase):
    def test_five_explicit_buffers_with_fixed_closures_and_approximations(self):
        buffers = self.payload["buffers"]
        self.assertEqual(tuple(item["species_id"] for item in buffers), manifest_module.EXPECTED_BUFFER_IDS)
        for index, record in enumerate(buffers):
            self.assertEqual(record["port_id"], f"buffer-{record['species_id']}")
            self.assertEqual(record["port_closure"], "required")
            self.assertEqual(record["variable_role"], "external")
            self.assertEqual(record["closure_mode"], "fixed_parameter")
            self.assertEqual(record["fixed_level"], 1.0)
            self.assertEqual(record["dropped_terms"], [f"d[{record['species_id']}]/dt"])
            self.assertEqual(
                record["approximation_id"], f"fixed-buffer-{record['species_id']}"
            )
            self.assertIn("synthetic", record["validity_domain"])
            self.assertEqual(record["chebi_id"], g1.G1_BUFFER_IDS[index][0])
        self.assertIs(self.payload["readiness"]["buffers_explicit"], True)

    def test_assembled_rate_laws_keep_named_buffer_constants(self):
        slice_ = g1.g1_assembly(g1.load_g1_rhea_projection())
        levels = dict(g1.declared_buffer_levels())
        mapped_chebi = set(g1.load_g1_rhea_projection().canonical_by_chebi)
        projection = g1.load_g1_rhea_projection()
        channel_by_reaction = {
            item.provenance[0]["reaction_id"]: item for item in slice_.model.channels
        }
        for reaction in projection.reactions:
            expected = {
                dict(g1.G1_BUFFER_IDS)[participant.chebi_id]
                for participant in reaction.reactants
                if participant.chebi_id not in mapped_chebi
            }
            constants = {
                node.id: node for node in channel_by_reaction[reaction.reaction_id].rate_dag.nodes
                if node.op == "constant"
            }
            self.assertEqual(set(constants), expected)
            for node_id, node in constants.items():
                self.assertEqual(node.metadata["closure_id"], f"close-buffer-{node_id}")
                self.assertEqual(node.params["value"], levels[node_id])
        status = {item.check_id: item.status for item in self.manifest.checks}
        self.assertIs(status["BUF-NAMED-CONSTANTS"], TestStatus.PASS)
        self.assertIs(status["BUF-FIXED-CLOSURES"], TestStatus.PASS)


class SyntheticKineticsTests(ManifestTestCase):
    def test_three_independent_declared_synthetic_overlays(self):
        kinetics = self.payload["synthetic_kinetics"]
        self.assertEqual(kinetics["rate_binding_role"], "arbitrary_declared_demonstration")
        self.assertFalse(kinetics["rate_inference_attempted"])
        self.assertEqual(kinetics["database_kinetic_parameters"], [])
        self.assertTrue(kinetics["not_real_kinetics"])
        self.assertEqual(
            tuple(item["reaction_id"] for item in kinetics["overlays"]),
            manifest_module.EXPECTED_REACTION_IDS,
        )
        identifiers = [item["overlay_id"] for item in kinetics["overlays"]]
        self.assertEqual(len(set(identifiers)), 3)
        parameters = [item["parameter"]["id"] for item in kinetics["overlays"]]
        self.assertEqual(len(set(parameters)), 3)
        for overlay in kinetics["overlays"]:
            parameter = overlay["parameter"]
            self.assertFalse(parameter["trainable"])
            self.assertIsNone(parameter["prior"])
            self.assertEqual(parameter["unit"], "1/s")
            self.assertEqual(parameter["declared_value"], g1.G1_DECLARED_RATE_VALUES[parameter["id"]])
            evidence = overlay["evidence"]
            self.assertEqual(evidence["evidence_level"], "synthetic_kinetic_assumption")
            self.assertTrue(evidence["not_real_kinetics"])
            self.assertEqual(evidence["database_kinetic_parameters"], [])
            self.assertIn("no kcat", evidence["statement"])
            self.assertIn("No biological kinetic validity", overlay["assumption"])

    def test_overlay_dag_digests_match_the_g1_overlays(self):
        expected = {
            item.overlay_id: item.rate_dag.digest for item in g1.g1_kinetic_overlays(
                g1.load_g1_rhea_projection()
            )
        }
        actual = {
            item["overlay_id"]: item["rate_dag_digest"]
            for item in self.payload["synthetic_kinetics"]["overlays"]
        }
        self.assertEqual(actual, expected)
        for overlay in self.payload["synthetic_kinetics"]["overlays"]:
            self.assertEqual(overlay["output_unit"], "1/s")
            self.assertFalse(overlay["parameter"]["trainable"])

    def test_trainable_rate_or_database_rate_is_rejected(self):
        payload = verified_payload(self.manifest)
        payload["synthetic_kinetics"]["overlays"][0]["parameter"]["trainable"] = True
        payload = rehash(payload)
        self.assertVerifyError(payload, "E-CAP-001", path_prefix="/synthetic_kinetics/overlays/0/parameter/trainable")

        payload = verified_payload(self.manifest)
        payload["synthetic_kinetics"]["overlays"][0]["parameter"]["prior"] = {"family": "normal"}
        payload = rehash(payload)
        self.assertVerifyError(payload, "E-CAP-001", path_prefix="/synthetic_kinetics/overlays/0/parameter/prior")

        payload = verified_payload(self.manifest)
        payload["synthetic_kinetics"]["database_kinetic_parameters"] = ["kcat"]
        payload = rehash(payload)
        self.assertVerifyError(payload, "E-CAP-001", path_prefix="/synthetic_kinetics/database_kinetic_parameters")


class AssemblyProblemTests(ManifestTestCase):
    def test_assembly_digests_match_direct_g1_recomputation(self):
        projection = g1.load_g1_rhea_projection()
        slice_ = g1.g1_assembly(projection)
        problem = g1.g1_problem(slice_, rate_bindings=g1.declared_rate_bindings(slice_))
        assembly = self.payload["assembly"]
        self.assertEqual(assembly["module_id"], g1.G1_MODULE_ID)
        self.assertEqual(assembly["module_version"], g1.G1_MODULE_VERSION)
        self.assertEqual(assembly["module_digest"], slice_.module_digest)
        self.assertEqual(assembly["plan_digest"], slice_.plan_digest)
        self.assertEqual(assembly["model_digest"], slice_.model_digest)
        self.assertEqual(assembly["problem"]["problem_digest"], problem.problem_digest)
        self.assertEqual(assembly["replay"]["module_digest"], slice_.module_digest)
        self.assertTrue(assembly["replay"]["match"])
        self.assertEqual(assembly["open_ports"], [])
        self.assertEqual(len(assembly["port_bindings"]), len(g1.G1_BUFFER_IDS))
        self.assertEqual(
            {item["closure_id"] for item in assembly["port_bindings"]},
            {f"close-buffer-{species_id}" for species_id in manifest_module.EXPECTED_BUFFER_IDS},
        )
        self.assertEqual(
            assembly["certificate_statuses"][f"{g1.G1_MODULE_ID}:pyrimidine_conservation"],
            TestStatus.PASS.value,
        )

    def test_problem_binds_synthetic_parameters_and_has_no_data_surface(self):
        problem = self.payload["assembly"]["problem"]
        self.assertEqual(set(problem["parameter_bindings"]), {
            f"{g1.G1_MODULE_ID}:{local}" for local in g1.G1_DECLARED_RATE_VALUES
        })
        self.assertEqual(
            problem["parameter_bindings"],
            {key: g1.G1_DECLARED_RATE_VALUES[key.rsplit(":", 1)[-1]] for key in problem["parameter_bindings"]},
        )
        self.assertEqual(problem["initial"], dict(g1.G1_DEFAULT_INITIAL))
        self.assertEqual(tuple(problem["time_span"]), g1.G1_DEFAULT_TIME_SPAN)
        self.assertEqual(problem["output_grid_points"], g1.G1_DEFAULT_OUTPUT_SLICES)
        self.assertEqual(problem["context"]["data_role"], "synthetic_structural_demonstration")
        self.assertFalse(problem["context"]["is_experimental_data"])
        self.assertFalse(problem["context"]["calibrated"])
        self.assertFalse(problem["context"]["real_kinetics_claimed"])
        self.assertEqual(problem["data_surface"]["observations"], [])
        self.assertEqual(problem["data_surface"]["interventions"], [])
        self.assertEqual(problem["data_surface"]["scheduled_events"], [])
        self.assertEqual(problem["data_surface"]["boundary"], {})
        self.assertEqual(problem["data_surface"]["inputs"], {})
        status = {item.check_id: item.status for item in self.manifest.checks}
        self.assertIs(status["PRB-BINDING-CLOSED"], TestStatus.PASS)
        self.assertIs(status["PRB-NO-DATA-SURFACE"], TestStatus.PASS)

    def test_fit_and_identify_gates_stay_closed(self):
        for flag in ("simulation_ready", "fit_ready", "identify_ready",
                     "real_kinetics_claimed", "rate_inference_attempted",
                     "absolute_concentration_claimed"):
            self.assertIs(self.payload["readiness"][flag], False, flag)
        status = {item.check_id: item.status for item in self.manifest.checks}
        self.assertIs(status["GATE-FIT-IDENTIFY-CLOSED"], TestStatus.PASS)
        self.assertIs(status["GATE-RATE-INFERENCE-CLOSED"], TestStatus.PASS)
        self.assertIs(status["CLAIM-REAL-KINETICS-NOT-VALIDATED"], TestStatus.NOT_TESTABLE)
        self.assertIs(status["CLAIM-ABSOLUTE-CONCENTRATION-NOT-VALIDATED"], TestStatus.NOT_TESTABLE)

    def test_recomputed_digest_cannot_hide_an_opened_fit_gate(self):
        payload = verified_payload(self.manifest)
        payload["readiness"]["fit_ready"] = True
        payload = rehash(payload)
        report = self.assertVerifyError(payload, "E-CAP-001", path_prefix="/readiness/fit_ready")
        self.assertTrue(any(item.path == "/manifest_digest" for item in report.errors))

    def test_removed_disabled_claim_is_rejected(self):
        payload = verified_payload(self.manifest)
        payload["claims"]["disabled"].remove("claim.parameter_estimate")
        payload = rehash(payload)
        self.assertVerifyError(payload, "E-CAP-001", path_prefix="/claims/disabled")


class OptionalExecutionTests(ManifestTestCase):
    def test_structure_only_mode_records_no_execution(self):
        self.assertIs(self.manifest.readiness["synthetic_ode_executed"], False)
        checks = {item.check_id: item for item in self.manifest.checks}
        self.assertIs(checks["EXEC-SYNTHETIC-ODE"].status, TestStatus.NOT_TESTABLE)
        self.assertFalse(checks["EXEC-SYNTHETIC-ODE"].blocking)
        self.assertNotIn(
            "execute_synthetic_ode", {item.step for item in self.manifest.provenance}
        )

    def test_optional_synthetic_execution_records_conservation_evidence(self):
        executed = manifest_module.build_stage_g1_manifest(execute_synthetic_demo=True)
        self.assertTrue(executed.valid)
        self.assertIs(executed.readiness["synthetic_ode_executed"], True)
        self.assertIs(executed.readiness["trajectory_conservation_demonstrated"], True)
        checks = {item.check_id: item for item in executed.checks}
        self.assertIs(checks["EXEC-SYNTHETIC-ODE"].status, TestStatus.PASS)
        self.assertTrue(checks["EXEC-SYNTHETIC-ODE"].blocking)
        self.assertIn(
            "execute_synthetic_ode", {item.step for item in executed.provenance}
        )
        self.assertNotEqual(executed.digest, self.manifest.digest)
        self.assertTrue(manifest_module.verify_stage_g1_manifest(executed).ok)
        # The structure-only manifest must not silently verify against an executed one.
        self.assertFalse(
            manifest_module.verify_stage_g1_manifest(
                executed, execute_synthetic_demo=False
            ).ok
        )


class VerifierTests(ManifestTestCase):
    def test_valid_manifest_reports_no_errors(self):
        for candidate in (
            self.manifest,
            self.manifest.to_dict(),
            json.loads(self.manifest.to_json()),
        ):
            report = manifest_module.verify_stage_g1_manifest(candidate)
            self.assertTrue(report.ok, [item.code for item in report.errors])
            self.assertEqual(report.errors, ())

    def test_non_mapping_candidate_is_rejected(self):
        report = manifest_module.verify_stage_g1_manifest("not-a-manifest")
        self.assertFalse(report.ok)
        self.assertIn("E-SCHEMA-001", {item.code for item in report.errors})

    def test_non_json_manifest_values_are_reported_not_raised(self):
        report = manifest_module.verify_stage_g1_manifest({"source": object()})
        self.assertFalse(report.ok)
        self.assertIn("E-SERIAL-001", {item.code for item in report.errors})

    def test_tampered_section_is_rejected_even_with_recomputed_digest(self):
        payload = verified_payload(self.manifest)
        payload["structure"]["reactions"][0]["direction"] = "right-to-left"
        payload = rehash(payload)
        report = self.assertVerifyError(payload, "E-SOURCE-001", path_prefix="/structure")
        self.assertTrue(any(item.path == "/manifest_digest" for item in report.errors))

    def test_missing_and_extra_sections_are_rejected(self):
        payload = verified_payload(self.manifest)
        del payload["buffers"]
        payload = rehash(payload)
        report = manifest_module.verify_stage_g1_manifest(payload)
        self.assertFalse(report.ok)
        self.assertIn(
            "E-SCHEMA-001",
            {item.code for item in report.errors if item.path == "/buffers"},
        )

        payload = verified_payload(self.manifest)
        payload["observation_panel"] = {"observations_bound": True}
        payload = rehash(payload)
        report = manifest_module.verify_stage_g1_manifest(payload)
        self.assertFalse(report.ok)
        self.assertIn(
            "E-SCHEMA-001",
            {item.code for item in report.errors if item.path == "/"},
        )

    def test_tampered_licence_and_check_status_are_rejected(self):
        payload = verified_payload(self.manifest)
        payload["source"]["rhea"]["license"] = "CC BY-NC 4.0"
        payload = rehash(payload)
        self.assertVerifyError(payload, "E-SOURCE-003", path_prefix="/source/rhea/license")

        payload = verified_payload(self.manifest)
        payload["checks"][0]["status"] = TestStatus.FAIL.value
        payload = rehash(payload)
        self.assertVerifyError(payload, "E-CAP-001", path_prefix="/checks/0/status")

    def test_verifier_detects_asset_failure(self):
        with tempfile.TemporaryDirectory(prefix="g1-verify-asset-") as temporary:
            target = Path(temporary) / FIXTURE.name
            shutil.copytree(FIXTURE, target)
            changed = target / "snapshot.json"
            changed.write_bytes(changed.read_bytes() + b"\n")
            report = manifest_module.verify_stage_g1_manifest(
                self.manifest, snapshot_path=changed,
            )
            self.assertFalse(report.ok)
            self.assertIn("E-SOURCE-001", {item.code for item in report.errors})


if __name__ == "__main__":
    unittest.main()
