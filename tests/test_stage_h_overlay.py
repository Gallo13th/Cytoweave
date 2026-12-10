"""Stage H-3a kinetic overlay contract: strict load, coverage, units, evidence.

Every rejection case is exercised through a mutated copy of the committed
fixture (or a deliberately malformed JSON text); the committed fixture is never
modified and no test touches the network.  The overlay is validated only -- no
pathway module is assembled and no ODE is executed (that is H-3b).
"""

import ast
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
import tempfile
import unicodedata
import unittest

from cytoweave.errors import REGISTERED_ERROR_CODES, ContractError
from cytoweave.rates import RateDAG
from cytoweave.stage_h_overlay import (
    ACCEPTED_DIRECTIONS,
    BUFFER_PARAMETER_IDS,
    DIRECTION_FORWARD,
    FIXTURE_OVERLAY_DIGEST,
    PARAMETER_ROLES,
    SCHEMA,
    STAGE_H_LITERATURE_PMIDS,
    STAGE_H_STATE_IDS,
    OverlayKey,
    OverlayParameter,
    OverlayRegistry,
    ReactionKinetics,
    StageHKineticOverlay,
    load_overlay,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "stage_h_human_glycolysis"
OVERLAY_PATH = FIXTURE_DIR / "kinetic_overlay.json"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_h_overlay.py"

EXPECTED_REACTIONS = {
    "R-HSA-70420": ("R-HSA-70420.7", "RHEA:17826"),
    "R-HSA-70471": ("R-HSA-70471.6", "RHEA:11817"),
    "R-HSA-70467": ("R-HSA-70467.8", "RHEA:16110"),
}
EXPECTED_PARAMETER_COUNT = 15


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OverlayCase(unittest.TestCase):
    """Shared strict-loading helpers over throw-away copies of the fixture."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="stage-h-3a-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self._counter = 0
        self.overlay = load_overlay(OVERLAY_PATH, expected_digest=FIXTURE_OVERLAY_DIGEST)

    # -- fresh copies ------------------------------------------------------

    def document(self) -> dict:
        return json.loads(OVERLAY_PATH.read_text(encoding="utf-8"))

    def parameter(self, parameter_id: str) -> dict:
        for parameter in self.document()["parameters"]:
            if parameter["id"] == parameter_id:
                return parameter
        raise AssertionError(f"unknown fixture parameter {parameter_id}")

    def reaction(self, reaction_id: str) -> dict:
        for reaction in self.document()["reactions"]:
            if reaction["reaction_id"] == reaction_id:
                return reaction
        raise AssertionError(f"unknown fixture reaction {reaction_id}")

    def dag(self, reaction_id: str) -> dict:
        return self.reaction(reaction_id)["rate_dag"]

    def node(self, reaction_id: str, node_id: str) -> dict:
        for node in self.dag(reaction_id)["nodes"]:
            if node["id"] == node_id:
                return node
        raise AssertionError(f"unknown fixture node {node_id}")

    # -- writers -----------------------------------------------------------

    def write_document(self, document: dict) -> Path:
        self._counter += 1
        path = self.root / f"overlay-{self._counter}.json"
        path.write_text(
            json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return path

    def write_text(self, text: str) -> Path:
        self._counter += 1
        path = self.root / f"overlay-{self._counter}.json"
        path.write_text(text, encoding="utf-8")
        return path

    def load_document(self, document: dict, **kwargs):
        return load_overlay(self.write_document(document), **kwargs)

    def load_text(self, text: str, **kwargs):
        return load_overlay(self.write_text(text), **kwargs)

    def override(self, mutate) -> Path:
        document = self.document()
        mutate(document)
        return self.write_document(document)

    # -- assertions --------------------------------------------------------

    def assertRejected(self, code: str, function, *args, **kwargs) -> ContractError:
        with self.assertRaises(ContractError) as caught:
            function(*args, **kwargs)
        codes = {item.code for item in caught.exception.report.errors}
        self.assertIn(code, codes, f"expected {code}; got {sorted(codes)}")
        return caught.exception

    def assertDocumentRejected(self, code: str, mutate) -> ContractError:
        return self.assertRejected(code, self.load_document, self.document_mutated(mutate))

    def document_mutated(self, mutate) -> dict:
        document = self.document()
        mutate(document)
        return document


# ---------------------------------------------------------------------------
# Valid fixture


class ValidOverlayTests(OverlayCase):
    def test_fixture_loads_with_documented_shape_and_pinned_digest(self):
        overlay = self.overlay
        self.assertIsInstance(overlay, StageHKineticOverlay)
        self.assertEqual(overlay.to_dict()["schema"], SCHEMA)
        self.assertEqual(overlay.overlay_id, "stage_h_human_glycolysis_kinetic_overlay_v1")
        self.assertEqual(overlay.version, "1.0.0")
        self.assertEqual(overlay.source_release, "98")
        self.assertEqual(overlay.variable_unit, "mM")
        self.assertEqual(overlay.time_unit, "s")
        self.assertEqual(overlay.state_ids, STAGE_H_STATE_IDS)
        self.assertEqual(len(overlay.reactions), len(EXPECTED_REACTIONS))
        self.assertEqual(len(overlay.parameters), EXPECTED_PARAMETER_COUNT)
        self.assertGreaterEqual(len(overlay.assumptions), 5)
        self.assertRegex(overlay.digest, r"^[0-9a-f]{64}$")
        self.assertEqual(overlay.digest, FIXTURE_OVERLAY_DIGEST)
        self.assertEqual(
            {key: str(value) for key, value in overlay.rate_unit.dimensions},
            {"amount": "1", "length": "-3", "time": "-1"},
        )

    def test_exact_three_reaction_coverage_and_identity(self):
        self.assertEqual(
            {reaction.reaction_id for reaction in self.overlay.reactions},
            set(EXPECTED_REACTIONS),
        )
        for reaction in self.overlay.reactions:
            with self.subTest(reaction=reaction.reaction_id):
                self.assertEqual(reaction.source, "Reactome")
                version, rhea = EXPECTED_REACTIONS[reaction.reaction_id]
                self.assertEqual(reaction.source_version, version)
                self.assertEqual(reaction.rhea_id, rhea)
                self.assertEqual(reaction.direction, DIRECTION_FORWARD)
                self.assertIn(reaction.direction, ACCEPTED_DIRECTIONS)
                self.assertTrue(reaction.assumption)
                self.assertEqual(
                    tuple(sorted(reaction.parameter_ids)), reaction.referenced_parameter_ids
                )
                self.assertEqual(
                    set(reaction.referenced_state_ids) - set(STAGE_H_STATE_IDS), set()
                )

    def test_rate_dags_are_reconstructed_with_strict_from_dict(self):
        for reaction in self.overlay.reactions:
            with self.subTest(reaction=reaction.reaction_id):
                payload = reaction.rate_dag.to_dict()
                self.assertEqual(payload["kind"], "RateDAG")
                rebuilt = RateDAG.from_dict(payload)
                self.assertEqual(rebuilt.digest, reaction.rate_dag.digest)
                self.assertEqual(rebuilt.output, reaction.rate_dag.output)
                self.assertEqual(
                    {node.id for node in rebuilt.nodes},
                    {node.id for node in reaction.rate_dag.nodes},
                )

    def test_declared_rate_laws_match_the_design_forms(self):
        # HK = mass action Glc/ATP * G6P Hill repression * Pi relief activation.
        hk_ops = {node.op for node in self.overlay.reaction("R-HSA-70420").rate_dag.nodes}
        self.assertEqual(hk_ops, {"parameter", "state", "mul", "hill_repress", "hill_activate"})
        hk_base = self.node("R-HSA-70420", "base_hk")
        self.assertEqual(hk_base["op"], "mul")
        self.assertEqual(set(hk_base["dependencies"]), {"k_hk", "glc", "atp"})
        hk_repression = self.node("R-HSA-70420", "g6p_repression")
        self.assertEqual(hk_repression["op"], "hill_repress")
        self.assertEqual(hk_repression["dependencies"], ["g6p"])
        self.assertEqual(hk_repression["params"]["K"], "km_g6p_hk")
        hk_relief = self.node("R-HSA-70420", "pi_relief")
        self.assertEqual(hk_relief["op"], "hill_activate")
        self.assertEqual(hk_relief["dependencies"], ["pi"])
        self.assertEqual(hk_relief["params"]["K"], "km_pi_hk")

        # GPI = forward mass action G6P -> F6P; the reverse is omitted and declared.
        gpi = self.overlay.reaction("R-HSA-70471")
        gpi_ops = {node.op for node in gpi.rate_dag.nodes}
        self.assertEqual(gpi_ops, {"parameter", "state", "mul"})
        self.assertIn("R-HSA-70475", gpi.assumption)
        self.assertEqual(self.node("R-HSA-70471", "gpi_rate")["dependencies"], ["k_gpi", "g6p"])

        # PFK = mass action F6P/ATP * ATP inhibition * AMP activation.
        pfk = self.overlay.reaction("R-HSA-70467")
        pfk_ops = {node.op for node in pfk.rate_dag.nodes}
        self.assertEqual(pfk_ops, {"parameter", "state", "mul", "hill_repress", "hill_activate"})
        pfk_base = self.node("R-HSA-70467", "pfk_mass_action")
        self.assertEqual(set(pfk_base["dependencies"]), {"k_pfk", "f6p", "atp"})
        inhibition = self.node("R-HSA-70467", "atp_inhibition")
        self.assertEqual(inhibition["op"], "hill_repress")
        self.assertEqual(inhibition["dependencies"], ["atp"])
        self.assertEqual(inhibition["params"]["K"], "km_atp_inh")
        activation = self.node("R-HSA-70467", "amp_activation")
        self.assertEqual(activation["op"], "hill_activate")
        self.assertEqual(activation["dependencies"], ["amp"])
        self.assertEqual(activation["params"]["K"], "km_amp_act")

    def test_buffers_are_overlay_parameters_not_rate_dag_states(self):
        overlay = self.overlay
        self.assertEqual(overlay.buffer_parameter_ids, tuple(sorted(BUFFER_PARAMETER_IDS)))
        self.assertEqual(
            overlay.buffer_parameter_ids,
            ("buffer_ADP", "buffer_AMP", "buffer_ATP", "buffer_Pi"),
        )
        for buffer_id in BUFFER_PARAMETER_IDS:
            parameter = overlay.parameter(buffer_id)
            self.assertIsInstance(parameter, OverlayParameter)
            self.assertEqual(parameter.role, "buffer")
            self.assertEqual(parameter.unit, "mM")
            self.assertGreater(parameter.value, 0.0)
            self.assertNotIn(buffer_id, overlay.state_ids)
        # Only Glc/G6P/F6P/F16BP are state nodes; currency pools are parameters.
        for reaction in overlay.reactions:
            state_names = {
                node.params["name"] for node in reaction.rate_dag.nodes if node.op == "state"
            }
            self.assertTrue(state_names.issubset(set(STAGE_H_STATE_IDS)))
            self.assertFalse(state_names & set(BUFFER_PARAMETER_IDS))
            buffer_nodes = {
                node.params["name"]
                for node in reaction.rate_dag.nodes
                if node.op == "parameter" and node.params["name"].startswith("buffer_")
            }
            if reaction.reaction_id == "R-HSA-70471":
                # GPI has no nucleotide cofactor: no buffer parameter is used.
                self.assertEqual(buffer_nodes, set())
            else:
                self.assertIn("buffer_ATP", buffer_nodes)

    def test_parameter_units_are_explicit_and_role_consistent(self):
        overlay = self.overlay
        self.assertEqual(overlay.parameter("k_GPI").unit, "1/s")
        self.assertEqual(overlay.parameter("k_HK").unit, "1/(mM*s)")
        self.assertEqual(overlay.parameter("k_PFK").unit, "1/(mM*s)")
        for parameter in overlay.parameters:
            with self.subTest(parameter=parameter.id):
                self.assertIn(parameter.role, PARAMETER_ROLES)
                if parameter.role == "km" or parameter.role == "buffer":
                    self.assertEqual(parameter.unit, "mM")
                elif parameter.role == "hill_exponent":
                    self.assertEqual(parameter.unit, "1")
        for reaction in overlay.reactions:
            output = reaction.rate_dag.nodes[
                [node.id for node in reaction.rate_dag.nodes].index(reaction.rate_dag.output)
            ]
            self.assertEqual(output.unit, "mM/s")

    def test_all_parameters_are_declared_synthetic_and_not_measured(self):
        overlay = self.overlay
        self.assertTrue(all(item.evidence_class == "declared_synthetic" for item in overlay.parameters))
        self.assertTrue(overlay.provenance["declared_synthetic"])
        statement = overlay.provenance["declared_synthetic_statement"].lower()
        self.assertIn("synthetic", statement)
        self.assertIn("not measured", statement)
        for parameter in overlay.parameters:
            with self.subTest(parameter=parameter.id):
                self.assertIn("not measured", parameter.notes.lower())
                for reference in parameter.references:
                    self.assertTrue(reference["metadata_only"])
        self.assertFalse(overlay.provenance["licensing"]["article_text_redistributed"])
        joint_assumptions = " ".join(overlay.assumptions).lower()
        self.assertIn("synthetic", joint_assumptions)
        self.assertIn("not measured", joint_assumptions)

    def test_regulation_hypotheses_cite_h2_pmids_as_metadata_only(self):
        overlay = self.overlay
        self.assertEqual(
            set(overlay.provenance["literature_pmids"]), set(STAGE_H_LITERATURE_PMIDS)
        )
        cited = {
            int(reference["pmid"])
            for parameter in overlay.parameters
            for reference in parameter.references
            if "pmid" in reference
        }
        self.assertEqual(cited, set(STAGE_H_LITERATURE_PMIDS))
        for parameter in overlay.parameters:
            for reference in parameter.references:
                self.assertEqual(reference["metadata_only"], True)
                self.assertTrue(reference["locator"])
                self.assertTrue(reference["isoform"])
                self.assertTrue(reference["species"])
                self.assertTrue(reference["conditions"])
                self.assertLessEqual(len(reference.get("note", "")), 400)
                self.assertNotIn("abstract", {key.lower() for key in reference})
        g6p_refs = self.parameter("km_g6p_hk")["references"]
        self.assertEqual({reference["pmid"] for reference in g6p_refs}, {9493266, 10387081})
        pfk_refs = self.parameter("km_atp_inh")["references"]
        self.assertEqual({reference["pmid"] for reference in pfk_refs}, {39183237, 33141153})

    def test_provenance_records_the_fixture_source_digests(self):
        digests = self.overlay.provenance["source_digests"]
        manifest = json.loads((FIXTURE_DIR / "snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(digests["reactome_snapshot.json"], _sha(FIXTURE_DIR / "reactome_snapshot.json"))
        self.assertEqual(digests["rhea_snapshot.json"], _sha(FIXTURE_DIR / "rhea_snapshot.json"))
        self.assertEqual(
            digests["regulation_evidence.json"], _sha(FIXTURE_DIR / "regulation_evidence.json")
        )
        self.assertIn("reactome_snapshot.json", manifest["files"])

    def test_overlay_records_are_frozen_and_accessor_checked(self):
        overlay = self.overlay
        with self.assertRaises(FrozenInstanceError):
            overlay.overlay_id = "changed"  # type: ignore[misc]
        parameter = overlay.parameter("buffer_ATP")
        with self.assertRaises(FrozenInstanceError):
            parameter.value = 99.0  # type: ignore[misc]
        self.assertRaises(ContractError, overlay.parameter, "no_such_parameter")
        self.assertRaises(ContractError, overlay.reaction, "no_such_reaction")

    def test_reaction_and_parameter_sub_digests_are_deterministic(self):
        first = self.overlay
        second = load_overlay(OVERLAY_PATH)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.digest, FIXTURE_OVERLAY_DIGEST)
        for reaction in first.reactions:
            with self.subTest(reaction=reaction.reaction_id):
                self.assertEqual(reaction.digest, second.reaction(reaction.reaction_id).digest)
                self.assertRegex(reaction.digest, r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# Strict JSON


class StrictJSONTests(OverlayCase):
    def test_duplicate_object_keys_are_rejected(self):
        text = OVERLAY_PATH.read_text(encoding="utf-8")
        marker = '"overlay_id": "stage_h_human_glycolysis_kinetic_overlay_v1",'
        self.assertIn(marker, text)
        tampered = text.replace(marker, marker + "\n  " + marker, 1)
        self.assertRejected("E-OVERLAY-001", self.load_text, tampered)

    def test_unknown_fields_are_rejected_at_every_level(self):
        def top_level(document: dict) -> None:
            document["unexpected"] = 1

        def nested_parameter(document: dict) -> None:
            document["parameters"][0]["typo"] = "value"

        def nested_reference(document: dict) -> None:
            document["parameters"][1]["references"][0]["abstract"] = "redistributed text"

        for mutate in (top_level, nested_parameter, nested_reference):
            with self.subTest(mutate=mutate.__name__):
                self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_non_finite_numbers_are_rejected(self):
        text = OVERLAY_PATH.read_text(encoding="utf-8")
        for token in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(token=token):
                tampered = text.replace('"value": 0.0025', f'"value": {token}', 1)
                self.assertNotEqual(tampered, text)
                self.assertRejected("E-NUM-001", self.load_text, tampered)

    def test_unsafe_integers_are_rejected(self):
        def mutate(document: dict) -> None:
            document["provenance"]["literature_pmids"][0] = 2**53

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_non_nfc_text_is_rejected_without_normalization(self):
        decomposed = unicodedata.normalize("NFD", "caf\u00e9")
        self.assertNotEqual(decomposed, unicodedata.normalize("NFC", decomposed))

        def mutate(document: dict) -> None:
            document["overlay_id"] = "overlay-" + decomposed

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_malformed_json_and_bom_are_rejected(self):
        self.assertRejected("E-OVERLAY-001", self.load_text, '{"schema": ')
        bom = b"\xef\xbb\xbf" + OVERLAY_PATH.read_bytes()
        path = self.root / "bom.json"
        path.write_bytes(bom)
        self.assertRejected("E-OVERLAY-001", load_overlay, path)

    def test_invalid_expected_digest_is_rejected(self):
        self.assertRejected(
            "E-OVERLAY-001", load_overlay, OVERLAY_PATH, expected_digest="not-a-digest"
        )
        wrong = "0" * 64
        self.assertRejected("E-OVERLAY-001", load_overlay, OVERLAY_PATH, expected_digest=wrong)

    def test_wrong_schema_identifier_is_rejected(self):
        def mutate(document: dict) -> None:
            document["schema"] = "cytoweave.stage_h.kinetic_overlay/v0"

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))


# ---------------------------------------------------------------------------
# Coverage / direction / DAG structure


class CoverageAndDAGTests(OverlayCase):
    def test_missing_executable_reaction_is_rejected(self):
        def mutate(document: dict) -> None:
            document["reactions"] = [
                reaction for reaction in document["reactions"] if reaction["reaction_id"] != "R-HSA-70467"
            ]

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_duplicate_executable_reaction_is_rejected(self):
        def mutate(document: dict) -> None:
            document["reactions"].append(json.loads(json.dumps(document["reactions"][0])))

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_unexpected_executable_reaction_is_rejected(self):
        def mutate(document: dict) -> None:
            gpi = next(item for item in document["reactions"] if item["reaction_id"] == "R-HSA-70471")
            gpi["reaction_id"] = "R-HSA-70475"
            gpi["source_version"] = "R-HSA-70475.6"
            gpi["rhea_id"] = "RHEA:11818"

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_direction_mismatch_is_rejected_with_direction_code(self):
        def mutate(document: dict) -> None:
            for reaction in document["reactions"]:
                if reaction["reaction_id"] == "R-HSA-70471":
                    reaction["direction"] = "right-to-left"

        self.assertRejected("E-DIRECTION-001", self.load_document, self.document_mutated(mutate))

    def test_source_version_and_rhea_mismatch_are_rejected(self):
        def bad_version(document: dict) -> None:
            document["reactions"][0]["source_version"] = "R-HSA-70420.6"

        def bad_rhea(document: dict) -> None:
            document["reactions"][0]["rhea_id"] = "RHEA:17825"

        for mutate in (bad_version, bad_rhea):
            with self.subTest(mutate=mutate.__name__):
                self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_undeclared_parameter_reference_is_rejected(self):
        def mutate(document: dict) -> None:
            for node in document["reactions"][0]["rate_dag"]["nodes"]:
                if node["id"] == "k_hk":
                    node["params"]["name"] = "k_unknown"

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_undeclared_state_reference_is_rejected(self):
        def mutate(document: dict) -> None:
            for node in document["reactions"][0]["rate_dag"]["nodes"]:
                if node["id"] == "glc":
                    node["params"]["name"] = "Glucose"

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_buffer_used_as_a_state_node_is_rejected(self):
        def mutate(document: dict) -> None:
            for node in document["reactions"][0]["rate_dag"]["nodes"]:
                if node["id"] == "atp":
                    node["op"] = "state"
                    node["params"] = {"name": "buffer_ATP"}

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_forbidden_leaf_ops_are_rejected(self):
        def mutate(document: dict) -> None:
            document["reactions"][1]["rate_dag"]["nodes"].append(
                {
                    "id": "time_leaf",
                    "op": "time",
                    "params": {},
                    "dependencies": [],
                    "unit": "s",
                    "metadata": {},
                }
            )

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_dag_cycle_is_rejected_by_the_strict_rate_dag_reader(self):
        def mutate(document: dict) -> None:
            for node in document["reactions"][0]["rate_dag"]["nodes"]:
                if node["id"] == "hk_base_repressed":
                    node["dependencies"] = ["hk_rate"]

        self.assertRejected("E-REF-001", self.load_document, self.document_mutated(mutate))

    def test_parameter_id_list_must_match_dag_references(self):
        def mutate(document: dict) -> None:
            document["reactions"][2]["parameter_ids"].remove("k_PFK")

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_reaction_owned_parameter_must_be_consumed_by_its_reaction(self):
        def mutate(document: dict) -> None:
            for parameter in document["parameters"]:
                if parameter["id"] == "km_g6p_hk":
                    parameter["target_reaction"] = "R-HSA-70471"

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_states_must_be_the_fixed_slice_states(self):
        def mutate(document: dict) -> None:
            document["state_ids"] = ["Glc", "G6P", "F6P"]

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_source_release_must_match_the_structural_fixture(self):
        def mutate(document: dict) -> None:
            document["source_release"] = "99"

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))


# ---------------------------------------------------------------------------
# Units


class UnitTests(OverlayCase):
    def test_unparseable_unit_is_rejected(self):
        def mutate(document: dict) -> None:
            next(item for item in document["parameters"] if item["id"] == "k_HK")["unit"] = "furlongs"

        self.assertRejected("E-UNIT-001", self.load_document, self.document_mutated(mutate))

    def test_rate_constant_with_wrong_dimensions_is_rejected(self):
        def mutate(document: dict) -> None:
            next(item for item in document["parameters"] if item["id"] == "k_GPI")["unit"] = "mM"

        self.assertRejected("E-UNIT-002", self.load_document, self.document_mutated(mutate))

    def test_km_in_a_different_scale_requires_an_explicit_conversion(self):
        def mutate(document: dict) -> None:
            next(item for item in document["parameters"] if item["id"] == "km_g6p_hk")["unit"] = "uM"

        self.assertRejected("E-UNIT-002", self.load_document, self.document_mutated(mutate))

    def test_hill_exponent_must_be_dimensionless(self):
        def mutate(document: dict) -> None:
            next(item for item in document["parameters"] if item["id"] == "n_g6p_hk")["unit"] = "mM"

        self.assertRejected("E-UNIT-002", self.load_document, self.document_mutated(mutate))

    def test_variable_and_time_units_must_be_concentration_and_time(self):
        def bad_variable(document: dict) -> None:
            document["variable_unit"] = "kg"

        def bad_time(document: dict) -> None:
            document["time_unit"] = "mM"

        for mutate in (bad_variable, bad_time):
            with self.subTest(mutate=mutate.__name__):
                self.assertRejected("E-UNIT-002", self.load_document, self.document_mutated(mutate))

    def test_rate_dag_output_unit_must_be_the_declared_rate_unit(self):
        def mutate(document: dict) -> None:
            for node in document["reactions"][0]["rate_dag"]["nodes"]:
                if node["id"] == "hk_rate":
                    node["unit"] = "1/s"

        self.assertRejected("E-UNIT-002", self.load_document, self.document_mutated(mutate))

    def test_state_node_unit_must_match_the_variable_unit_without_conversion(self):
        def mutate(document: dict) -> None:
            for node in document["reactions"][0]["rate_dag"]["nodes"]:
                if node["id"] == "glc":
                    node["unit"] = "uM"

        self.assertRejected("E-UNIT-002", self.load_document, self.document_mutated(mutate))


# ---------------------------------------------------------------------------
# Domain and evidence


class DomainAndEvidenceTests(OverlayCase):
    def test_negative_or_zero_parameter_values_are_rejected(self):
        for value in (-0.1, 0.0):
            def mutate(document: dict, value=value) -> None:
                next(item for item in document["parameters"] if item["id"] == "k_HK")["value"] = value

            with self.subTest(value=value):
                self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_negative_km_is_rejected(self):
        def mutate(document: dict) -> None:
            next(item for item in document["parameters"] if item["id"] == "km_g6p_hk")["value"] = -0.5

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_non_finite_number_inside_a_rate_dag_is_rejected(self):
        text = OVERLAY_PATH.read_text(encoding="utf-8")
        tampered = text.replace('"metadata": {}', '"metadata": {"x": NaN}', 1)
        self.assertNotEqual(tampered, text)
        self.assertRejected("E-NUM-001", self.load_text, tampered)

    def test_hill_exponent_must_be_positive(self):
        def mutate(document: dict) -> None:
            next(item for item in document["parameters"] if item["id"] == "n_atp_inh")["value"] = 0.0

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(mutate))

    def test_unknown_role_and_evidence_class_are_rejected(self):
        def bad_role(document: dict) -> None:
            next(item for item in document["parameters"] if item["id"] == "k_HK")["role"] = "magic"

        def bad_class(document: dict) -> None:
            next(item for item in document["parameters"] if item["id"] == "k_HK")["evidence_class"] = "guessed"

        self.assertRejected("E-OVERLAY-001", self.load_document, self.document_mutated(bad_role))
        self.assertRejected("E-EVIDENCE-001", self.load_document, self.document_mutated(bad_class))

    def test_literature_class_requires_kinetic_evidence_references(self):
        def mutate(document: dict) -> None:
            parameter = next(item for item in document["parameters"] if item["id"] == "k_GPI")
            parameter["evidence_class"] = "literature_measured"

        self.assertRejected("E-EVIDENCE-001", self.load_document, self.document_mutated(mutate))

    def test_declared_synthetic_must_be_flagged_in_provenance(self):
        def mutate(document: dict) -> None:
            document["provenance"]["declared_synthetic"] = False

        self.assertRejected("E-EVIDENCE-001", self.load_document, self.document_mutated(mutate))

    def test_declared_synthetic_cannot_claim_a_measured_reference(self):
        def mutate(document: dict) -> None:
            reference = next(
                item for item in document["parameters"] if item["id"] == "km_g6p_hk"
            )["references"][0]
            reference["metadata_only"] = False

        self.assertRejected("E-EVIDENCE-001", self.load_document, self.document_mutated(mutate))

    def test_literature_reference_requires_a_locator_and_full_conditions(self):
        def no_locator(document: dict) -> None:
            reference = next(
                item for item in document["parameters"] if item["id"] == "km_g6p_hk"
            )["references"][0]
            reference.pop("pmid")
            reference.pop("doi")

        def no_species(document: dict) -> None:
            reference = next(
                item for item in document["parameters"] if item["id"] == "km_g6p_hk"
            )["references"][0]
            reference.pop("species")

        def no_metadata_only_flag(document: dict) -> None:
            reference = next(
                item for item in document["parameters"] if item["id"] == "km_g6p_hk"
            )["references"][0]
            reference.pop("metadata_only")

        for mutate in (no_locator, no_species, no_metadata_only_flag):
            with self.subTest(mutate=mutate.__name__):
                self.assertRejected("E-EVIDENCE-001", self.load_document, self.document_mutated(mutate))

    def test_declared_synthetic_note_must_not_masquerade_as_measured(self):
        def mutate(document: dict) -> None:
            next(item for item in document["parameters"] if item["id"] == "k_HK")[
                "notes"
            ] = "Measured value from an in vitro assay."

        self.assertRejected("E-EVIDENCE-001", self.load_document, self.document_mutated(mutate))

    def test_conditions_must_match_the_evidence_class(self):
        def mutate(document: dict) -> None:
            next(item for item in document["parameters"] if item["id"] == "k_HK")["conditions"][
                "condition_status"
            ] = "measured"

        self.assertRejected("E-EVIDENCE-001", self.load_document, self.document_mutated(mutate))

    def test_unknown_review_status_is_rejected(self):
        def mutate(document: dict) -> None:
            next(item for item in document["parameters"] if item["id"] == "k_HK")[
                "review_status"
            ] = "guessed"

        self.assertRejected("E-EVIDENCE-001", self.load_document, self.document_mutated(mutate))

    def test_h2_regulation_pmids_cannot_be_dropped(self):
        def mutate(document: dict) -> None:
            document["provenance"]["literature_pmids"].remove(33141153)

        self.assertRejected("E-EVIDENCE-001", self.load_document, self.document_mutated(mutate))

    def test_overlong_reference_note_is_rejected(self):
        def mutate(document: dict) -> None:
            reference = next(
                item for item in document["parameters"] if item["id"] == "km_g6p_hk"
            )["references"][0]
            reference["note"] = "x" * 401

        self.assertRejected("E-EVIDENCE-001", self.load_document, self.document_mutated(mutate))

    def test_assumptions_must_carry_the_declared_synthetic_boundary(self):
        def mutate(document: dict) -> None:
            document["assumptions"] = [f"Assumption {index}" for index in range(len(document["assumptions"]))]

        self.assertRejected("E-EVIDENCE-001", self.load_document, self.document_mutated(mutate))


# ---------------------------------------------------------------------------
# Digest determinism / overlay-structure separation


class DigestTests(OverlayCase):
    def test_digest_is_independent_of_key_and_collection_order(self):
        document = self.document()
        reordered = dict(reversed(list(document.items())))
        reordered["reactions"] = list(reversed(reordered["reactions"]))
        reordered["parameters"] = list(reversed(reordered["parameters"]))
        path = self.root / "reordered.json"
        path.write_text(
            json.dumps(reordered, indent=2, sort_keys=False, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        reordered_overlay = load_overlay(path)
        self.assertEqual(reordered_overlay.digest, self.overlay.digest)

    def test_changing_any_kinetic_value_changes_the_overlay_digest(self):
        def mutate(document: dict) -> None:
            next(item for item in document["parameters"] if item["id"] == "k_GPI")["value"] = 0.021

        changed = self.load_document(self.document_mutated(mutate))
        # The overlay digest pins the parameter values; the per-reaction digest
        # pins only the rate-law structure/references, so it must stay stable.
        self.assertNotEqual(changed.digest, self.overlay.digest)
        for reaction_id in EXPECTED_REACTIONS:
            with self.subTest(reaction=reaction_id):
                self.assertEqual(
                    changed.reaction(reaction_id).digest,
                    self.overlay.reaction(reaction_id).digest,
                )

    def test_overlay_digest_does_not_modify_structural_fixture_bytes(self):
        before = {path.name: _sha(path) for path in FIXTURE_DIR.glob("*.json") if path.name != "kinetic_overlay.json"}
        load_overlay(OVERLAY_PATH, expected_digest=FIXTURE_OVERLAY_DIGEST)
        after = {path.name: _sha(path) for path in FIXTURE_DIR.glob("*.json") if path.name != "kinetic_overlay.json"}
        self.assertEqual(before, after)


# ---------------------------------------------------------------------------
# Registry


class RegistryTests(OverlayCase):
    def test_registry_resolves_every_executable_reaction_exactly(self):
        registry = OverlayRegistry([self.overlay])
        self.assertEqual(len(registry.keys), len(EXPECTED_REACTIONS))
        self.assertEqual(
            registry.keys,
            tuple(sorted(registry.keys, key=lambda item: (item.source, item.release, item.reaction_id, item.direction))),
        )
        for reaction_id, (version, rhea) in EXPECTED_REACTIONS.items():
            with self.subTest(reaction=reaction_id):
                kinetics = registry.resolve("Reactome", "98", reaction_id, DIRECTION_FORWARD)
                self.assertIsInstance(kinetics, ReactionKinetics)
                self.assertEqual(kinetics.reaction_id, reaction_id)
                self.assertEqual(kinetics.source_version, version)
                self.assertEqual(kinetics.rhea_id, rhea)
                self.assertEqual(registry.resolve_key(OverlayKey("Reactome", "98", reaction_id, DIRECTION_FORWARD)), kinetics)
        self.assertEqual(
            registry.resolve("Reactome", "98", "R-HSA-70471"),
            registry.resolve("Reactome", "98", "R-HSA-70471", DIRECTION_FORWARD),
        )
        self.assertEqual(len(registry.overlays), 1)
        self.assertRegex(registry.digest, r"^[0-9a-f]{64}$")
        self.assertEqual(registry.digest, OverlayRegistry([load_overlay(OVERLAY_PATH)]).digest)

    def test_uncovered_registry_key_is_rejected(self):
        registry = OverlayRegistry([self.overlay])
        self.assertRejected(
            "E-OVERLAY-001",
            registry.resolve,
            "Reactome",
            "98",
            "R-HSA-70475",
            DIRECTION_FORWARD,
        )
        self.assertRejected("E-OVERLAY-001", registry.resolve, "KEGG", "98", "R-HSA-70420", DIRECTION_FORWARD)

    def test_wrong_direction_is_rejected_without_implicit_reuse(self):
        registry = OverlayRegistry([self.overlay])
        self.assertRejected(
            "E-DIRECTION-001",
            registry.resolve,
            "Reactome",
            "98",
            "R-HSA-70420",
            "right-to-left",
        )

    def test_registry_ambiguity_is_rejected(self):
        duplicate_key_overlay = replace(self.overlay, overlay_id="stage_h_human_glycolysis_kinetic_overlay_v1_copy")
        self.assertRejected(
            "E-OVERLAY-001",
            OverlayRegistry,
            [self.overlay, duplicate_key_overlay],
        )
        self.assertRejected("E-OVERLAY-001", OverlayRegistry, [self.overlay, self.overlay])

    def test_registry_rejects_invalid_overlays(self):
        broken = replace(self.overlay, state_ids=("Glc",))
        self.assertRejected("E-OVERLAY-001", OverlayRegistry, [broken])

    def test_registry_digest_changes_when_the_overlay_changes(self):
        def mutate(document: dict) -> None:
            next(item for item in document["parameters"] if item["id"] == "k_HK")["value"] = 0.003

        changed = self.load_document(self.document_mutated(mutate))
        self.assertNotEqual(
            OverlayRegistry([self.overlay]).digest,
            OverlayRegistry([changed]).digest,
        )


# ---------------------------------------------------------------------------
# Offline / provenance / code registration


class ContractHygieneTests(unittest.TestCase):
    def test_loader_uses_no_network_and_no_execution(self):
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        forbidden_imports = {"subprocess", "socket", "urllib", "http", "requests", "ssl", "ftplib"}
        forbidden_calls = {"eval", "exec", "compile", "__import__", "open", "input"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden_imports)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden_imports)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, forbidden_calls)

    def test_every_emitted_code_is_registered(self):
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        emitted = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if __import__("re").fullmatch(r"[EW]-[A-Z0-9-]+", node.value):
                    emitted.add(node.value)
        self.assertTrue(emitted)
        self.assertTrue(emitted.issubset(REGISTERED_ERROR_CODES), sorted(emitted - REGISTERED_ERROR_CODES))
        required = {
            "E-OVERLAY-001",
            "E-EVIDENCE-001",
            "E-UNIT-001",
            "E-UNIT-002",
            "E-DIRECTION-001",
            "E-NUM-001",
        }
        self.assertTrue(required.issubset(emitted), sorted(required - emitted))

    def test_fixture_contains_no_article_text_or_article_payload(self):
        raw = OVERLAY_PATH.read_text(encoding="utf-8")
        self.assertNotIn('"abstract"', raw.lower())
        self.assertNotIn("full text", raw.lower())
        self.assertNotIn("http://", raw.lower())
        self.assertNotIn("https://", raw.lower())
        document = json.loads(raw)
        self.assertFalse(document["provenance"]["licensing"]["article_text_redistributed"])
        for parameter in document["parameters"]:
            self.assertLessEqual(len(json.dumps(parameter["references"])), 12000)

    def test_no_kinetics_are_presented_as_measured(self):
        overlay = load_overlay(OVERLAY_PATH, expected_digest=FIXTURE_OVERLAY_DIGEST)
        self.assertTrue(all(item.evidence_class == "declared_synthetic" for item in overlay.parameters))
        self.assertEqual(
            {item.evidence_class for item in overlay.parameters},
            {"declared_synthetic"},
        )
        # H-3a is a validation layer only: no execution/readiness claim is made.
        module_text = MODULE_PATH.read_text(encoding="utf-8")
        for forbidden in ("simulate_ready=True", "fit_ready=True", "identify_ready=True"):
            self.assertNotIn(forbidden, module_text)


if __name__ == "__main__":
    unittest.main()
