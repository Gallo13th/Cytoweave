"""Stage O-2 frozen module-graph, registry, adjudication and gate tests.

These tests pin the properties ``docs/design/stage-o-multi-module-pathways.md``
§3, §3.2, §3.3 and §6 require from O-2:

* four frozen module graphs with the declared nodes/edges/exits; the ERK module
  reuses the Stage N-1 six nodes and six edges (including ``DUSP6 -| ERK``)
  node-for-node and edge-for-edge;
* node registration (molecular state/compartment/unit/inputs/update rule) and
  edge registration (sign/mechanism/evidence/context) close in both directions:
  every edge is consumed by exactly one node input and every dependency has an
  evidence-backed edge;
* the parameter registry declares ``fixed|fit|derived`` with unit, interval,
  owner and source; fixed values are scale conventions, fit values carry bounds
  and no default, derived values declare their formula and dependencies, and no
  citation is fabricated;
* cell-line inputs map every declared molecular state to a declared measurement
  family and frozen bounded transform; gating RB1/PTEN/TP53 states refuse on
  missing value and are never mean-imputed;
* drug MOA/target adjudication maps only exact declared class tokens to declared
  graph targets; ambiguous, multi-target, pan-family, out-of-window and
  RAF-dimer-paroxism annotations are ``UNADJUDICATED`` with reasons and never
  produce a sensitivity value;
* the completeness gate checks target -> readout reachability, active-path
  closure, declared parameter/evidence/input traceability, gating-input
  availability, zero-dose/vehicle identity, perturbation placement and the
  freeze bundle; failures are refusals with reason codes;
* crosstalk candidates are frozen closed and may only be opened with verified
  evidence plus a pre-registered comparison;
* the committed fixture is self-authored deterministic CC0 data with pinned
  bytes/digests; the loader is offline and writes nothing.

All negative cases operate on throw-away copies or directly constructed
records; the committed fixture bytes are never modified.
"""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from cytoweave.errors import ContractError
import cytoweave.stage_n_pathways as stage_n
import cytoweave.stage_o_graph as graph
import cytoweave.stage_o_registry as registry


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_o_graph"
GRAPH_MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_o_graph.py"
REGISTRY_MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_o_registry.py"

#: Pinned byte digests of the committed self-authored fixture.  A deliberate
#: regeneration must update these pins in the same change; silent drift fails.
PINNED_DIGESTS = {
    "README.md": "f1f9f037bf08f288dddfe366d74e362b1aa85b39bbd30c3971837b415b6769b3",
    "drugs.json": "9f900fe032af284953efb51c1f8033359b906e579e23977e12b22327c8d72d52",
    "inputs.json": "7a6087e556830a99715551faf09118ccc59fd5a87f4db33bc501491d27778417",
    "manifest.json": "9dce88cb3a003bc044f33199c95cce20db9216c33d480535f507eba28cb52dfd",
    "module_graphs.json": "e147c0e6e68797442862ee9bb0301e5df8d1308fb0bd1ddc6ff5ffe2b8e3e873",
    "parameters.json": "2df04ac5618a30b472665b17af9d78a82aba031be5f628756e9ef34f8b7ca7f5",
}
CONTENT_DIGEST = "7e99c453d84fa66b75a5845f3a0be8a86bd315fc807ecf371d84fbe570f702e9"
GRAPH_HASH = "84e9bee3ed621e132c2151e3ade006142ac11e0fc8313b9ad065a32109e3f874"
EVIDENCE_HASH = "6299c4a9e61c7b72ab085ba3b2e007ffdb3f011d382566c326e0d3debfa81de3"
MODULE_SET_DIGEST = "e5bd940566f77976c34312067e4e84a8179e2c31077d66d0cf4184892cf6b1a2"
PARAMETER_MASK = "655957c2600d0d36120c0dd8df12fc5660e98c78fcb8da62352c1622e33a70f6"
MAPPING_HASH = "ad585fafe194de9e7e6df0aa27b32f863df2e5f1ad9c15f1d0d42b99dd20cbf5"
CELL_INPUT_HASH = "5fa0f8851710b7710c4774755442bf5a777af0f254930f24ba9d5d075777d0a9"
DRUG_MAPPING_HASH = "93c9226e5db52e9d1ec151053ce21be90e6a2f8441a2554db04829ab046f26bf"
PARAMETERS_DIGEST = "f631e45f24e1ec0204d559ae7b01a8ae92cab90addd8b6f66e60ea4c9c9cd71d"
DRUG_TABLE_DIGEST = "efcb4c49b8c2d0158a484814f81c0f8189c01f8f80c72401e8db519e7e96e9cb"
MODULE_HASHES = {
    "erk_mapk_cascade": "2c86c6b5db0ab911a213fe3f8eacba2edcf310fca4ce00e3e11e0da08e715e68",
    "pi3k_akt_pathway": "180bbcf0e381e80c86bbbf8c5d66f7d4018970d357dd4029116ea2324608e987",
    "cdk4_6_rb1_pathway": "227c78527a1fd505bef6e1a6ad37b060709e4f1eead8b5de26adffec433e5251",
    "dna_damage_apoptosis_pathway": "28732caafa7482059517ddbe4161f238b42bcdb6aa5eb8a7629dbfd4e2cb29a1",
}
PINNED_COUNTS = {
    "modules": 4,
    "nodes": 35,
    "edges": 38,
    "evidence_records": 30,
    "parameters": 29,
    "fixed_parameters": 9,
    "fit_parameters": 13,
    "derived_parameters": 7,
    "cell_input_mappings": 25,
    "cell_input_profiles": 4,
    "drugs": 15,
    "adjudicated_drugs": 7,
    "unadjudicated_drugs": 8,
    "crosstalk_candidates": 1,
    "closed_crosstalk": 1,
    "enabled_crosstalk": 0,
}

FORBIDDEN_NETWORK_MODULES = frozenset(
    {"socket", "urllib", "http", "requests", "ftplib", "smtplib", "ssl", "aiohttp", "httpx"}
)
FORBIDDEN_FIT_PREFIXES = ("fit", "predict", "train", "calibrate")
TEST_SPLIT_HASH = "a" * 64


# ---------------------------------------------------------------------------
# Helpers


def _sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.write_bytes(
        (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
    )


def _codes(caught: unittest.case._AssertRaisesContext) -> list[str]:
    return [diagnostic.code for diagnostic in caught.exception.report.errors]


def _copy_fixture(destination: Path) -> Path:
    target = destination / "stage_o_graph"
    shutil.copytree(FIXTURES, target)
    return target


def _resync_member(root: Path, name: str, raw: bytes) -> None:
    """Update one throw-away manifest member and the content digest."""

    manifest = _read_json(root / "manifest.json")
    for member in manifest["files"]:
        if member["path"] != name:
            continue
        member["bytes"] = len(raw)
        member["sha256"] = hashlib.sha256(raw).hexdigest()
        from cytoweave.specs import stable_digest

        manifest["content_digest"] = stable_digest(
            {"files": {item["path"]: item["sha256"] for item in manifest["files"]}}
        )
        _write_json(root / "manifest.json", manifest)
        return
    raise AssertionError(f"undeclared member {name}")


def _edge_tuple(module: graph.ModuleGraph) -> tuple[tuple[str, str, str, int, str, bool], ...]:
    return tuple(
        (edge.edge_id, edge.source, edge.target, edge.sign, edge.mechanism_class, edge.is_feedback)
        for edge in module.edges
    )


def _module(module_id: str) -> graph.ModuleGraph:
    return graph.MODULE_MAP[module_id]


def _custom_module_set(module: graph.ModuleGraph) -> graph.ModuleSet:
    return replace(
        graph.MODULE_SET,
        modules=tuple(
            module if item.module_id == module.module_id else item
            for item in graph.MODULE_SET.modules
        ),
    )


# ---------------------------------------------------------------------------
# Committed fixture


class TestFixturePins(unittest.TestCase):
    def test_committed_fixture_file_digests(self) -> None:
        for name, expected in PINNED_DIGESTS.items():
            with self.subTest(name=name):
                self.assertEqual(_sha256_path(FIXTURES / name), expected)

    def test_manifest_identity_and_counts(self) -> None:
        manifest = _read_json(FIXTURES / "manifest.json")
        self.assertEqual(manifest["schema"], registry.FIXTURE_SCHEMA)
        self.assertEqual(manifest["fixture_id"], registry.FIXTURE_ID)
        self.assertEqual(manifest["fixture_version"], registry.FIXTURE_VERSION)
        self.assertEqual(manifest["license"], "CC0-1.0")
        self.assertFalse(manifest["network_used"])
        self.assertFalse(manifest["real_data"])
        self.assertFalse(manifest["semantics"]["response_columns_read"])
        self.assertFalse(manifest["semantics"]["parameters_fitted"])
        self.assertFalse(manifest["semantics"]["black_box"])
        self.assertTrue(manifest["semantics"]["crosstalk_default_off"])
        self.assertEqual(manifest["counts"], PINNED_COUNTS)
        self.assertEqual(manifest["content_digest"], CONTENT_DIGEST)
        self.assertEqual(len(manifest["files"]), 5)

    def test_loader_returns_pinned_digests(self) -> None:
        snapshot = registry.load_fixture()
        self.assertEqual(snapshot.schema, registry.SNAPSHOT_SCHEMA)
        self.assertEqual(snapshot.content_digest, CONTENT_DIGEST)
        self.assertEqual(snapshot.counts, PINNED_COUNTS)
        self.assertEqual(snapshot.graph_hash, GRAPH_HASH)
        self.assertEqual(snapshot.evidence_hash, EVIDENCE_HASH)
        self.assertEqual(snapshot.module_set_digest, MODULE_SET_DIGEST)
        self.assertEqual(snapshot.parameter_mask, PARAMETER_MASK)
        self.assertEqual(snapshot.mapping_hash, MAPPING_HASH)
        self.assertEqual(snapshot.drug_count, PINNED_COUNTS["drugs"])
        self.assertEqual(snapshot.adjudicated_count, PINNED_COUNTS["adjudicated_drugs"])
        self.assertEqual(snapshot.unadjudicated_count, PINNED_COUNTS["unadjudicated_drugs"])
        self.assertEqual(
            snapshot.manifest_digest, _sha256_path(FIXTURES / "manifest.json")
        )

    def test_expected_digest_mismatch_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            registry.load_fixture(expected_digest="0" * 64)
        self.assertIn("E-REF-001", _codes(caught))

    def test_loader_writes_nothing(self) -> None:
        before = {name: _sha256_path(FIXTURES / name) for name in PINNED_DIGESTS}
        registry.load_fixture()
        after = {name: _sha256_path(FIXTURES / name) for name in PINNED_DIGESTS}
        self.assertEqual(before, after)

    def test_committed_fixture_matches_writer(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            target = Path(raw) / "stage_o_graph"
            registry.write_synthetic_fixture(target)
            for name in PINNED_DIGESTS:
                with self.subTest(name=name):
                    self.assertEqual((target / name).read_bytes(), (FIXTURES / name).read_bytes())

    def test_writer_requires_force_on_non_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            target = Path(raw) / "stage_o_graph"
            target.mkdir()
            (target / "junk.txt").write_bytes(b"junk")
            with self.assertRaises(ContractError) as caught:
                registry.write_synthetic_fixture(target)
            self.assertIn("E-SCHEMA-001", _codes(caught))
            registry.write_synthetic_fixture(target, force=True)
            self.assertTrue((target / "manifest.json").is_file())

    def test_tampered_member_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = _copy_fixture(Path(raw))
            path = root / "parameters.json"
            path.write_bytes(path.read_bytes() + b"tamper\n")
            with self.assertRaises(ContractError) as caught:
                registry.load_fixture(root)
            self.assertIn("E-REF-001", _codes(caught))

    def test_manifest_unknown_key_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = _copy_fixture(Path(raw))
            manifest = _read_json(root / "manifest.json")
            manifest["unexpected"] = True
            _write_json(root / "manifest.json", manifest)
            with self.assertRaises(ContractError) as caught:
                registry.load_fixture(root)
            self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_manifest_real_data_flag_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = _copy_fixture(Path(raw))
            manifest = _read_json(root / "manifest.json")
            manifest["real_data"] = True
            _write_json(root / "manifest.json", manifest)
            with self.assertRaises(ContractError) as caught:
                registry.load_fixture(root)
            self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_manifest_count_tamper_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = _copy_fixture(Path(raw))
            manifest = _read_json(root / "manifest.json")
            manifest["counts"]["nodes"] = 99
            _write_json(root / "manifest.json", manifest)
            with self.assertRaises(ContractError) as caught:
                registry.load_fixture(root)
            self.assertIn("E-REF-001", _codes(caught))

    def test_declared_projection_drift_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = _copy_fixture(Path(raw))
            path = root / "parameters.json"
            payload = _read_json(path)
            payload["parameters"][0]["value"] = 0.123456
            raw_bytes = (
                json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            ).encode("utf-8")
            path.write_bytes(raw_bytes)
            _resync_member(root, "parameters.json", raw_bytes)
            with self.assertRaises(ContractError) as caught:
                registry.load_fixture(root)
            self.assertIn("E-REF-001", _codes(caught))


# ---------------------------------------------------------------------------
# Frozen module structure


class TestErkParity(unittest.TestCase):
    def test_erk_nodes_match_stage_n(self) -> None:
        module = _module(stage_n.MODULE_ID)
        self.assertEqual(module.node_ids, stage_n.NODE_IDS)
        self.assertEqual(module.module_id, stage_n.MODULE_ID)
        self.assertEqual(module.version, stage_n.MODULE_VERSION)
        self.assertEqual(module.derived_from, "cytoweave.stage_n_pathways.PATHWAY_MODULE")
        self.assertEqual(len(module.nodes), 6)
        self.assertEqual(len(module.edges), 6)

    def test_erk_edges_match_stage_n(self) -> None:
        module = _module(stage_n.MODULE_ID)
        self.assertEqual(_edge_tuple(module), stage_n.ERK_EDGE_SPECIFICATIONS)
        feedback = [edge for edge in module.edges if edge.is_feedback]
        self.assertEqual(len(feedback), 1)
        self.assertEqual((feedback[0].source, feedback[0].target, feedback[0].sign), ("DUSP6", "ERK", -1))
        self.assertEqual(
            module.feedback_solutions[0].feedback_edges, ("DUSP6_INHIBITS_ERK",)
        )
        self.assertEqual(module.feedback_solutions[0].cycle_nodes, ("ERK", "DUSP6"))

    def test_erk_node_members_follow_stage_n(self) -> None:
        expected = {
            node.node_id: node.member_genes for node in stage_n.PATHWAY_MODULE.nodes
        }
        for node in _module(stage_n.MODULE_ID).nodes:
            self.assertEqual(node.merged_members, expected[node.node_id])
            self.assertFalse(node.drug_target_eligible and node.gate_id is not None)

    def test_erk_reachability_and_readout(self) -> None:
        module = _module(stage_n.MODULE_ID)
        self.assertEqual(
            module.downstream("EGFR"),
            ("RAS_GTP", "RAF", "MEK", "ERK", "DUSP6"),
        )
        self.assertEqual(
            module.upstream("ERK"),
            ("EGFR", "RAS_GTP", "RAF", "MEK", "ERK", "DUSP6"),
        )
        self.assertEqual(
            [readout.readout_id for readout in module.readouts],
            ["erk_proliferation_drive"],
        )
        self.assertEqual(module.readouts_reached("RAF"), ("erk_proliferation_drive",))
        self.assertEqual(module.readouts_reached("DUSP6"), ("erk_proliferation_drive",))
        self.assertEqual(module.graph_hash, MODULE_HASHES[stage_n.MODULE_ID])

    def test_erk_frozen_scope(self) -> None:
        self.assertEqual(
            graph.MODULE_IDS,
            (
                stage_n.MODULE_ID,
                "pi3k_akt_pathway",
                "cdk4_6_rb1_pathway",
                "dna_damage_apoptosis_pathway",
            ),
        )
        self.assertTrue(graph.MODULE_SET.scope.frozen_structure)
        self.assertFalse(graph.MODULE_SET.scope.black_box)
        self.assertFalse(graph.MODULE_SET.scope.network_access)
        self.assertFalse(graph.MODULE_SET.scope.per_cell_free_parameters)
        self.assertFalse(graph.MODULE_SET.scope.time_resolved)
        self.assertTrue(graph.MODULE_SET.scope.crosstalk_default_off)


class TestModuleStructure(unittest.TestCase):
    def test_four_modules_and_counts(self) -> None:
        self.assertEqual(len(graph.MODULES), 4)
        expected = {
            "erk_mapk_cascade": (6, 6),
            "pi3k_akt_pathway": (8, 10),
            "cdk4_6_rb1_pathway": (6, 5),
            "dna_damage_apoptosis_pathway": (15, 17),
        }
        for module in graph.MODULES:
            with self.subTest(module=module.module_id):
                self.assertEqual((len(module.nodes), len(module.edges)), expected[module.module_id])
                self.assertEqual(MODULE_HASHES[module.module_id], module.graph_hash)
                self.assertTrue(module.scope_exclusions)
        self.assertEqual(graph.MODULE_SET.node_count, PINNED_COUNTS["nodes"])
        self.assertEqual(graph.MODULE_SET.edge_count, PINNED_COUNTS["edges"])
        self.assertEqual(graph.MODULE_SET.graph_hash, GRAPH_HASH)
        self.assertEqual(graph.MODULE_SET.evidence_hash, EVIDENCE_HASH)
        self.assertEqual(graph.MODULE_SET.digest, MODULE_SET_DIGEST)

    def test_pi3k_structure(self) -> None:
        module = _module("pi3k_akt_pathway")
        self.assertEqual(
            _edge_tuple(module),
            (
                ("RTK_ACTIVATES_PI3K_ALPHA", "RTK", "PI3K_ALPHA", 1, "activation", False),
                ("RTK_ACTIVATES_PI3K_BETA", "RTK", "PI3K_BETA", 1, "activation", False),
                ("PI3K_ALPHA_PRODUCES_PIP3", "PI3K_ALPHA", "PIP3", 1, "production", False),
                ("PI3K_BETA_PRODUCES_PIP3", "PI3K_BETA", "PIP3", 1, "production", False),
                ("PTEN_REMOVES_PIP3", "PTEN", "PIP3", -1, "removal", False),
                ("PIP3_RECRUITS_PDK1", "PIP3", "PDK1", 1, "recruitment", False),
                ("PIP3_RECRUITS_MTORC2", "PIP3", "MTORC2", 1, "recruitment", False),
                ("PIP3_RECRUITS_AKT", "PIP3", "AKT", 1, "recruitment", False),
                ("PDK1_ACTIVATES_AKT", "PDK1", "AKT", 1, "activation", False),
                ("MTORC2_ACTIVATES_AKT", "MTORC2", "AKT", 1, "activation", False),
            ),
        )
        pip3 = module.node_map["PIP3"]
        self.assertEqual(pip3.unit, "fraction_of_pool")
        self.assertEqual(pip3.update_rule, "production_removal_ratio")
        self.assertEqual(pip3.scale_parameter, "pi3k_phospholipid_pool")
        pten_edge = module.edge_map["PTEN_REMOVES_PIP3"]
        self.assertEqual(pten_edge.mechanism_class, "removal")
        self.assertEqual(pten_edge.weight_parameter, "pi3k_pten_consumption_gain")
        beta = module.node_map["PI3K_BETA"]
        self.assertEqual(beta.gate_id, "beta_branch_evidence")
        self.assertFalse(module.gate_map["beta_branch_evidence"].default_enabled)
        self.assertIn("PI3K_BETA", module.node_ids)
        self.assertNotIn("PI3K_BETA", module.active_nodes())
        self.assertEqual(module.readout_map["akt_survival_drive"].role, "survival")

    def test_cdk_structure(self) -> None:
        module = _module("cdk4_6_rb1_pathway")
        self.assertEqual(
            _edge_tuple(module),
            (
                ("CYCLIN_D_ASSEMBLES_COMPLEX", "CYCLIN_D", "CYCLIN_CDK_COMPLEX", 1, "assembly", False),
                ("CDK46_ASSEMBLES_COMPLEX", "CDK46", "CYCLIN_CDK_COMPLEX", 1, "assembly", False),
                ("P16_INHIBITS_COMPLEX", "P16", "CYCLIN_CDK_COMPLEX", -1, "inhibition", False),
                ("CYCLIN_CDK_PHOSPHORYLATES_RB", "CYCLIN_CDK_COMPLEX", "RB_ACTIVE", -1, "inhibition", False),
                ("RB_ACTIVE_INHIBITS_E2F", "RB_ACTIVE", "E2F", -1, "inhibition", False),
            ),
        )
        rb = module.node_map["RB_ACTIVE"]
        self.assertEqual(rb.update_rule, "pool_partition")
        self.assertEqual(rb.unit, "fraction_of_pool")
        self.assertEqual(rb.scale_parameter, "cdk_rb_pool_reference")
        roles = {(item.kind, item.ref, item.role) for item in rb.inputs}
        self.assertIn(("cell", "cdk_rb1_available_pool", "available_pool"), roles)
        self.assertIn(("node", "CYCLIN_CDK_COMPLEX", "inhibition"), roles)
        self.assertEqual(module.node_map["E2F"].update_rule, "release_from_inhibition")
        self.assertEqual(module.readout_map["e2f_g1s_drive"].role, "proliferation")

    def test_dna_structure(self) -> None:
        module = _module("dna_damage_apoptosis_pathway")
        self.assertEqual(len(module.edges), 17)
        self.assertEqual(module.node_map["TOP1_POISON"].molecular_state, "poison_complex_occupancy")
        self.assertEqual(module.node_map["TOP2_POISON"].molecular_state, "poison_complex_occupancy")
        self.assertTrue(module.node_map["TOP1_POISON"].drug_target_eligible)
        self.assertTrue(module.node_map["TOP2_POISON"].drug_target_eligible)
        self.assertTrue(module.node_map["BCL2"].drug_target_eligible)
        self.assertEqual(
            module.edge_map["BCL2_INHIBITS_MOMP"].mechanism_class, "inhibition"
        )
        self.assertEqual(
            module.edge_map["P53_INDUCES_P21"].mechanism_class,
            "transcriptional_induction",
        )
        self.assertEqual(
            module.edge_map["P53_INDUCES_PUMA"].mechanism_class,
            "transcriptional_induction",
        )
        self.assertIn("PUMA_ACTIVATES_BAX_BAK", module.edge_map)
        self.assertIn("BAX_BAK_CAUSES_MOMP", module.edge_map)
        self.assertIn("MOMP_ACTIVATES_CASP9", module.edge_map)
        self.assertIn("CASP9_ACTIVATES_CASP3", module.edge_map)
        self.assertIn("REPAIR_REMOVES_DAMAGE", module.edge_map)
        self.assertTrue(module.edge_map["REPAIR_REMOVES_DAMAGE"].is_feedback)
        # No mandatory SLFN11 -> p53 edge and no SLFN11 node.
        self.assertNotIn("SLFN11", module.node_ids)
        for edge in module.edges:
            self.assertNotEqual((edge.source, edge.target), ("SLFN11", "P53"))
        readouts = {readout.readout_id: readout.role for readout in module.readouts}
        self.assertEqual(
            readouts,
            {"dna_checkpoint_arrest": "arrest", "dna_apoptotic_execution": "death"},
        )
        self.assertEqual(
            module.feedback_solutions[0].feedback_edges, ("REPAIR_REMOVES_DAMAGE",)
        )

    def test_merged_nodes_register_rationale(self) -> None:
        for module in graph.MODULES:
            for node in module.nodes:
                with self.subTest(module=module.module_id, node=node.node_id):
                    if len(node.merged_members) > 1:
                        self.assertTrue(node.merge_rationale)
                        self.assertTrue(node.lost_information)
                    else:
                        self.assertEqual(node.merge_rationale, "")
                        self.assertEqual(node.lost_information, "")
        merged = {
            node.node_id
            for module in graph.MODULES
            for node in module.nodes
            if len(node.merged_members) > 1
        }
        self.assertTrue({"RAS_GTP", "RAF", "MEK", "ERK", "MTORC2", "AKT", "CDK46", "REPAIR", "BAX_BAK"} <= merged)

    def test_audit_all_modules_closed(self) -> None:
        audit = graph.audit_module_set(graph.MODULE_SET)
        self.assertTrue(audit.ok)
        self.assertEqual(audit.findings, ())
        for module_audit in audit.module_audits:
            with self.subTest(module=module_audit.module_id):
                self.assertTrue(module_audit.ok)
                self.assertEqual(module_audit.findings, ())
        active = {item.module_id: item.active_node_count for item in audit.module_audits}
        self.assertEqual(active["pi3k_akt_pathway"], 7)
        self.assertEqual(active["erk_mapk_cascade"], 6)
        self.assertEqual(active["dna_damage_apoptosis_pathway"], 15)

    def test_objects_are_frozen_and_deterministic(self) -> None:
        node = _module("erk_mapk_cascade").nodes[0]
        with self.assertRaises(FrozenInstanceError):
            node.label = "changed"  # type: ignore[misc]
        self.assertEqual(
            graph.MODULE_SET.digest, graph.MODULE_SET.digest
        )
        self.assertEqual(graph.MODULE_SET.graph_hash, GRAPH_HASH)
        self.assertEqual(graph.MODULE_SET.evidence_hash, EVIDENCE_HASH)


# ---------------------------------------------------------------------------
# Semantic rejection of unknown/incorrect structure


class TestUnknownAndSemanticRejection(unittest.TestCase):
    def setUp(self) -> None:
        self.erk = _module(stage_n.MODULE_ID)

    def test_unknown_edge_target_rejected(self) -> None:
        edge = replace(self.erk.edge_map["RAF_ACTIVATES_MEK"], target="NOSUCH_NODE")
        with self.assertRaises(ContractError) as caught:
            replace(self.erk, edges=tuple(edge if item.edge_id == edge.edge_id else item for item in self.erk.edges))
        self.assertIn("E-MAP-001", _codes(caught))

    def test_unknown_evidence_rejected(self) -> None:
        edge = replace(
            self.erk.edge_map["RAF_ACTIVATES_MEK"], evidence_id="not_declared_evidence"
        )
        with self.assertRaises(ContractError) as caught:
            replace(self.erk, edges=tuple(edge if item.edge_id == edge.edge_id else item for item in self.erk.edges))
        self.assertIn("E-REF-001", _codes(caught))

    def test_wrong_sign_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            replace(self.erk.edge_map["RAF_ACTIVATES_MEK"], sign=-1)
        self.assertIn("E-EVIDENCE-001", _codes(caught))

    def test_self_edge_rejected(self) -> None:
        with self.assertRaises(ContractError):
            replace(self.erk.edge_map["RAF_ACTIVATES_MEK"], target="RAF")

    def test_missing_feedback_solution_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            replace(self.erk, feedback_solutions=())
        self.assertIn("E-EVIDENCE-001", _codes(caught))

    def test_removed_edge_leaves_unconsumed_input(self) -> None:
        with self.assertRaises(ContractError) as caught:
            replace(
                self.erk,
                edges=tuple(
                    edge for edge in self.erk.edges if edge.edge_id != "RAF_ACTIVATES_MEK"
                ),
            )
        self.assertIn("E-MAP-001", _codes(caught))

    def test_wrong_node_input_role_rejected(self) -> None:
        raf = self.erk.node_map["RAF"]
        inputs = tuple(
            graph.NodeInput(kind="node", ref="RAS_GTP", role="inhibition")
            if item.kind == "node"
            else item
            for item in raf.inputs
        )
        with self.assertRaises(ContractError) as caught:
            replace(self.erk, nodes=tuple(replace(node, inputs=inputs) if node.node_id == "RAF" else node for node in self.erk.nodes))
        self.assertIn("E-MAP-001", _codes(caught))

    def test_unit_mismatch_rejected(self) -> None:
        raf = self.erk.node_map["RAF"]
        with self.assertRaises(ContractError) as caught:
            replace(self.erk, nodes=tuple(replace(node, unit="fraction_of_pool") if node.node_id == "RAF" else node for node in self.erk.nodes))
        self.assertIn("E-UNIT-001", _codes(caught))

    def test_merged_node_without_rationale_rejected(self) -> None:
        raf = self.erk.node_map["RAF"]
        with self.assertRaises(ContractError) as caught:
            replace(self.erk, nodes=tuple(replace(node, merge_rationale="") if node.node_id == "RAF" else node for node in self.erk.nodes))
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_threshold_gate_without_threshold_rejected(self) -> None:
        dna = _module("dna_damage_apoptosis_pathway")
        node = dna.node_map["ATR_CHK1"]
        with self.assertRaises(ContractError) as caught:
            replace(dna, nodes=tuple(replace(item, threshold_parameter=None) if item.node_id == "ATR_CHK1" else item for item in dna.nodes))
        self.assertIn("E-EVIDENCE-001", _codes(caught))
        self.assertEqual(node.threshold_parameter, "dna_checkpoint_threshold")

    def test_unknown_cell_input_rejected(self) -> None:
        egfr = self.erk.node_map["EGFR"]
        with self.assertRaises(ContractError) as caught:
            replace(self.erk, nodes=tuple(replace(node, inputs=(graph.NodeInput(kind="cell", ref="not_mapped", role="modifier"),)) if node.node_id == "EGFR" else node for node in self.erk.nodes))
        self.assertIn("E-MAP-001", _codes(caught))

    def test_evidence_resolution_rules(self) -> None:
        with self.assertRaises(ContractError):
            graph.EvidenceRecord(
                evidence_id="bad_pointer",
                kind="structural_declaration",
                stable_id="docs/design/stage-o-multi-module-pathways.md",
                release="v84",
                display_name="x",
                locator="x",
                summary="x",
                resolution="design_pointer",
            )
        with self.assertRaises(ContractError):
            graph.EvidenceRecord(
                evidence_id="bad_resolved",
                kind="structural_declaration",
                stable_id="docs/design/stage-o-multi-module-pathways.md",
                release="v84",
                display_name="x",
                locator="x",
                summary="x",
                resolution="resolved",
                verified=False,
            )
        resolved = graph.EvidenceRecord(
            evidence_id="good_resolved",
            kind="structural_declaration",
            stable_id="docs/design/stage-o-multi-module-pathways.md",
            release="Stage-L-snapshot-1",
            display_name="x",
            locator="x",
            summary="x",
            resolution="resolved",
            verified=True,
        )
        self.assertTrue(resolved.verified)

    def test_reactome_evidence_requires_human_taxon(self) -> None:
        with self.assertRaises(ContractError):
            graph.EvidenceRecord(
                evidence_id="mouse_entry",
                kind="reactome_entry",
                stable_id="R-MMU-5673001",
                release=graph.UNRESOLVED_RELEASE,
                display_name="x",
                locator="x",
                summary="x",
                taxon=10090,
            )


# ---------------------------------------------------------------------------
# State equations and edge transfer


class TestUpdateRules(unittest.TestCase):
    def test_production_removal_ratio_and_zero_boundary(self) -> None:
        self.assertAlmostEqual(
            graph.evaluate_update_rule(
                "production_removal_ratio",
                (("production", 0.3), ("removal", 0.1)),
            ),
            0.75,
            places=12,
        )
        self.assertEqual(
            graph.evaluate_update_rule(
                "production_removal_ratio",
                (("production", 0.0), ("removal", 0.0)),
            ),
            0.0,
        )
        self.assertEqual(
            graph.evaluate_update_rule(
                "production_removal_ratio",
                (("production", 0.0), ("removal", 0.5)),
            ),
            0.0,
        )

    def test_product_and_gate_boundaries(self) -> None:
        self.assertEqual(
            graph.evaluate_update_rule(
                "bounded_product",
                (("activation", 0.8), ("activation", 0.0)),
            ),
            0.0,
        )
        self.assertAlmostEqual(
            graph.evaluate_update_rule(
                "bounded_product",
                (("activation", 0.8), ("modifier", 0.5)),
            ),
            0.4,
            places=12,
        )
        self.assertAlmostEqual(
            graph.evaluate_update_rule(
                "bounded_product",
                (("activation", 0.8), ("modifier", 0.5), ("inhibition", 0.5)),
            ),
            0.2,
            places=12,
        )
        self.assertEqual(
            graph.evaluate_update_rule(
                "gated_sum",
                (("activation", 0.9), ("gate", 0.0)),
            ),
            0.0,
        )

    def test_pool_partition_variants(self) -> None:
        self.assertEqual(
            graph.evaluate_update_rule(
                "pool_partition",
                (("available_pool", 0.0), ("inhibition", 0.5)),
            ),
            0.0,
        )
        self.assertAlmostEqual(
            graph.evaluate_update_rule(
                "pool_partition",
                (("available_pool", 1.0), ("inhibition", 0.25)),
            ),
            0.75,
            places=12,
        )
        self.assertAlmostEqual(
            graph.evaluate_update_rule(
                "release_from_inhibition", (("inhibition", 0.8),)
            ),
            0.2,
            places=12,
        )
        self.assertEqual(
            graph.evaluate_update_rule(
                "release_from_inhibition", (("inhibition", 1.0),)
            ),
            0.0,
        )

    def test_threshold_gate_inequality(self) -> None:
        self.assertEqual(
            graph.evaluate_update_rule("threshold_gate", (("activation", 0.5),), threshold=0.5),
            0.0,
        )
        self.assertEqual(
            graph.evaluate_update_rule("threshold_gate", (("activation", 0.6),), threshold=0.5),
            1.0,
        )
        self.assertEqual(
            graph.evaluate_update_rule("threshold_gate", (("activation", 0.4),), threshold=0.5),
            0.0,
        )

    def test_direct_state_and_input_validation(self) -> None:
        self.assertAlmostEqual(
            graph.evaluate_update_rule("direct_state", (("functional_state", 0.7),)),
            0.7,
            places=12,
        )
        with self.assertRaises(ContractError):
            graph.evaluate_update_rule("not_a_rule", (("activation", 0.5),))
        with self.assertRaises(ContractError):
            graph.evaluate_update_rule("opposing_drive", (("activation", 1.5),))
        with self.assertRaises(ContractError):
            graph.evaluate_update_rule("opposing_drive", (("inhibition", 0.5),))
        with self.assertRaises(ContractError):
            graph.evaluate_update_rule("production_removal_ratio", (("production", 0.2),))

    def test_edge_contribution_semantics(self) -> None:
        edge = _module(stage_n.MODULE_ID).edge_map["RAF_ACTIVATES_MEK"]
        self.assertAlmostEqual(graph.edge_contribution(edge, 0.5, weight=2.0), 1.0, places=12)
        self.assertEqual(graph.edge_contribution(edge, 0.0), 0.0)
        inhibition = _module("cdk4_6_rb1_pathway").edge_map["RB_ACTIVE_INHIBITS_E2F"]
        self.assertLess(graph.edge_contribution(inhibition, 0.5), 0.0)
        with self.assertRaises(ContractError):
            graph.edge_contribution(edge, 0.5, weight=-1.0)

    def test_drug_perturbation_and_vehicle_identity(self) -> None:
        self.assertEqual(graph.drug_occupancy(0.0, log_potency_uM=0.0), 0.0)
        self.assertAlmostEqual(
            graph.drug_occupancy(1.0, log_potency_uM=0.0), 0.5, places=12
        )
        low = graph.drug_occupancy(0.01, log_potency_uM=0.0)
        high = graph.drug_occupancy(10.0, log_potency_uM=0.0)
        self.assertLess(low, high)
        self.assertLess(high, 1.0)
        self.assertEqual(
            graph.apply_inhibitory_perturbation(0.37, 0.0), 0.37
        )
        self.assertEqual(graph.apply_poison_perturbation(0.37, 0.0), 0.0)
        self.assertAlmostEqual(
            graph.apply_inhibitory_perturbation(0.37, 0.5), 0.185, places=12
        )
        self.assertAlmostEqual(
            graph.apply_poison_perturbation(0.37, 0.5), 0.185, places=12
        )
        with self.assertRaises(ContractError):
            graph.drug_occupancy(-1.0, log_potency_uM=0.0)
        with self.assertRaises(ContractError):
            graph.drug_occupancy(float("nan"), log_potency_uM=0.0)


# ---------------------------------------------------------------------------
# Parameter registry


class TestParameterRegistry(unittest.TestCase):
    def test_declared_counts_and_mask(self) -> None:
        registry_object = registry.PARAMETER_REGISTRY
        self.assertEqual(len(registry_object.parameters), PINNED_COUNTS["parameters"])
        self.assertEqual(len(registry_object.fixed_parameters), PINNED_COUNTS["fixed_parameters"])
        self.assertEqual(len(registry_object.fit_parameters), PINNED_COUNTS["fit_parameters"])
        self.assertEqual(len(registry_object.derived_parameters), PINNED_COUNTS["derived_parameters"])
        self.assertEqual(registry_object.unknown_parameter_count, PINNED_COUNTS["fit_parameters"])
        self.assertEqual(
            registry_object.frozen_parameter_count,
            PINNED_COUNTS["fixed_parameters"] + PINNED_COUNTS["derived_parameters"],
        )
        self.assertEqual(registry_object.mask_hash, PARAMETER_MASK)
        self.assertEqual(registry_object.digest, PARAMETERS_DIGEST)

    def test_expected_parameter_names(self) -> None:
        names = set(registry.PARAMETER_REGISTRY.names)
        for name in (
            "reference_drive",
            "edge_unit_stoichiometry",
            "drug_hill_exponent",
            "erk_dusp6_feedback_gain",
            "pi3k_pten_consumption_gain",
            "cdk_rb_phosphorylation_gain",
            "dna_damage_clearance_gain",
            "pi3k_phospholipid_pool",
            "cdk_rb_pool_reference",
            "dna_repair_flux_cap",
            "dna_checkpoint_threshold",
            "dna_execution_threshold",
            "readout_proliferation_amplitude",
            "readout_death_amplitude",
            "readout_death_threshold",
            "drug_log_potency_syn_raf_1",
            "drug_potency_um_syn_raf_1",
        ):
            with self.subTest(name=name):
                self.assertIn(name, names)

    def test_fixed_fit_derived_status_rules(self) -> None:
        for spec in registry.PARAMETER_REGISTRY.parameters:
            with self.subTest(parameter=spec.parameter_id):
                self.assertEqual(spec.unit, registry.ROLE_UNITS[spec.role])
                if spec.is_fixed:
                    self.assertIsNotNone(spec.value)
                    self.assertFalse(spec.expression)
                    self.assertFalse(spec.depends_on)
                    self.assertIn(
                        spec.source.kind,
                        {"preregistered_scale_convention", "literature_value", "measured_value"},
                    )
                elif spec.is_fit:
                    self.assertIsNone(spec.value)
                    self.assertIsNotNone(spec.bounds)
                    assert spec.bounds is not None
                    self.assertLess(spec.bounds[0], spec.bounds[1])
                    self.assertIn(
                        spec.source.kind, {"fit_specification", "training_estimate"}
                    )
                else:
                    self.assertIsNone(spec.value)
                    self.assertTrue(spec.expression)
                    self.assertTrue(spec.depends_on)
                    self.assertEqual(spec.source.kind, "derived_definition")
                    for dependency in spec.depends_on:
                        self.assertIn(dependency, registry.PARAMETER_MAP)

    def test_no_fabricated_citations(self) -> None:
        for spec in registry.PARAMETER_REGISTRY.parameters:
            with self.subTest(parameter=spec.parameter_id):
                self.assertIsNone(spec.source.citation)
                self.assertFalse(spec.source.verified)
                self.assertTrue(spec.source.reference)
                self.assertNotEqual(spec.source.kind, "literature_value")

    def test_owner_closure(self) -> None:
        self.assertEqual(registry.validate_registry_closure(), ())
        for spec in registry.PARAMETER_REGISTRY.parameters:
            with self.subTest(parameter=spec.parameter_id):
                self.assertTrue(spec.owner)
                self.assertIn(
                    spec.module_id,
                    {"module_set", *graph.MODULE_IDS},
                )

    def test_unknown_parameter_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            registry.PARAMETER_REGISTRY.by_name("not_a_parameter")
        self.assertIn("E-MAP-001", _codes(caught))

    def test_invalid_parameters_rejected(self) -> None:
        fixed_source = registry.ParameterSource(
            kind="preregistered_scale_convention", reference="declared"
        )
        fit_source = registry.ParameterSource(kind="fit_specification", reference="declared")
        derived_source = registry.ParameterSource(kind="derived_definition", reference="declared")
        with self.assertRaises(ContractError):
            registry.ParameterSpec(
                parameter_id="p", module_id="module_set", owner="module_set:nodes",
                unit="dimensionless", role="node_reference", status="fixed",
                source=fixed_source, applicable_context=("generic",),
            )
        with self.assertRaises(ContractError):
            registry.ParameterSpec(
                parameter_id="p", module_id="module_set", owner="module_set:nodes",
                unit="dimensionless", role="node_reference", status="fit",
                source=fit_source, applicable_context=("generic",), bounds=(0.0, 1.0), value=0.5,
            )
        with self.assertRaises(ContractError):
            registry.ParameterSpec(
                parameter_id="p", module_id="module_set", owner="module_set:nodes",
                unit="dimensionless", role="node_reference", status="fit",
                source=fit_source, applicable_context=("generic",),
            )
        with self.assertRaises(ContractError):
            registry.ParameterSpec(
                parameter_id="p", module_id="module_set", owner="module_set:nodes",
                unit="dimensionless", role="node_reference", status="derived",
                source=derived_source, applicable_context=("generic",),
            )
        with self.assertRaises(ContractError):
            registry.ParameterSpec(
                parameter_id="p", module_id="module_set", owner="module_set:nodes",
                unit="m", role="node_reference", status="fixed",
                source=fixed_source, applicable_context=("generic",), value=1.0,
            )
        with self.assertRaises(ContractError):
            registry.ParameterSpec(
                parameter_id="p", module_id="module_set", owner="module_set:nodes",
                unit="dimensionless", role="node_reference", status="fit",
                source=fixed_source, applicable_context=("generic",), bounds=(0.0, 1.0),
            )
        with self.assertRaises(ContractError):
            registry.ParameterRegistry(
                schema=registry.PARAMETER_REGISTRY_SCHEMA,
                version="1",
                parameters=(registry.PARAMETER_REGISTRY.parameters[0],),
            )

    def test_citation_requires_verified_literature_source(self) -> None:
        with self.assertRaises(ContractError):
            registry.ParameterSource(
                kind="literature_value", reference="paper", verified=False, citation="PMID:12345678"
            )
        with self.assertRaises(ContractError):
            registry.ParameterSource(
                kind="fit_specification", reference="fit", verified=True, citation="PMID:12345678"
            )
        source = registry.ParameterSource(
            kind="literature_value",
            reference="verified paper",
            verified=True,
            citation="PMID:12345678",
        )
        self.assertTrue(source.verified)


# ---------------------------------------------------------------------------
# Cell-line input mapping and profiles


class TestCellInputMapping(unittest.TestCase):
    def test_every_module_input_mapped(self) -> None:
        declared = {
            requirement.input_id
            for module in graph.MODULES
            for requirement in module.cell_inputs
        }
        mapped = {mapping.input_id for mapping in registry.INPUT_MAPPINGS}
        self.assertEqual(declared, mapped)
        self.assertEqual(len(registry.INPUT_MAPPINGS), PINNED_COUNTS["cell_input_mappings"])
        self.assertEqual(registry.CELL_INPUT_HASH, CELL_INPUT_HASH)

    def test_gating_inputs_refuse_imputation(self) -> None:
        gating = {
            "pi3k_pten_functional_state",
            "cdk_rb1_available_pool",
            "dna_tp53_functional_state",
        }
        for mapping in registry.INPUT_MAPPINGS:
            with self.subTest(input_id=mapping.input_id):
                self.assertEqual(mapping.dataset_column, registry.DATASET_COLUMNS[mapping.feature_kind])
                self.assertIn(mapping.transform, registry.FEATURE_TRANSFORMS[mapping.feature_kind])
                if mapping.input_id in gating:
                    self.assertTrue(mapping.gating)
                    self.assertEqual(mapping.missing_policy, "refuse")
                    self.assertIsNone(mapping.reference_value)
                else:
                    self.assertFalse(mapping.gating)
                    if mapping.feature_kind == "hotspot":
                        self.assertIn(
                            mapping.missing_policy,
                            {"absence_means_not_mutated", "impute_training_median"},
                        )
                    else:
                        self.assertEqual(mapping.missing_policy, "impute_training_median")
                        self.assertIsNotNone(mapping.reference_value)

    def test_profiles_are_complete_and_explicit(self) -> None:
        self.assertEqual(len(registry.FIXTURE_PROFILES), PINNED_COUNTS["cell_input_profiles"])
        expected_missing = {
            "ACH-900001": (),
            "ACH-900002": (),
            "ACH-900003": (),
            "ACH-900004": (
                "cdk_rb1_available_pool",
                "dna_tp53_functional_state",
                "pi3k_pten_functional_state",
            ),
        }
        for profile in registry.FIXTURE_PROFILES:
            with self.subTest(profile=profile.cell_line_id):
                self.assertEqual(profile.missing_inputs, expected_missing[profile.cell_line_id])
                self.assertEqual(
                    set(profile.values), {mapping.input_id for mapping in registry.INPUT_MAPPINGS}
                )
        self.assertEqual(registry.PROFILE_MAP["ACH-900004"].value("dna_tp53_functional_state"), None)
        with self.assertRaises(ContractError):
            registry.PROFILE_MAP["ACH-900001"].value("not_mapped")

    def test_invalid_profiles_rejected(self) -> None:
        with self.assertRaises(ContractError):
            registry.CellLineInputProfile(cell_line_id="ACH-900001", values={})
        with self.assertRaises(ContractError):
            registry.CellLineInputProfile(cell_line_id="ACH-900001", values={"bad": 0.5})
        with self.assertRaises(ContractError):
            registry.CellLineInputProfile(
                cell_line_id="not-a-cell-line", values={"erk_braf_hotspot": 1.0}
            )
        with self.assertRaises(ContractError):
            registry.CellLineInputProfile(
                cell_line_id="ACH-999999", values={"erk_braf_hotspot": 1.5}
            )

    def test_missing_policy_and_transform_validation(self) -> None:
        with self.assertRaises(ContractError):
            registry.CellInputMapping(
                input_id="x", module_id="erk_mapk_cascade", gene="BRAF",
                feature_kind="hotspot", dataset_column="CCLE_mutations",
                transform="hotspot_bool", reference_value=0.0,
                missing_policy="refuse", gating=False,
                applicable_context=("generic",), description="bad",
            )
        with self.assertRaises(ContractError):
            registry.CellInputMapping(
                input_id="x", module_id="erk_mapk_cascade", gene="BRAF",
                feature_kind="expression", dataset_column="CCLE_expression",
                transform="hotspot_bool", reference_value=0.5,
                missing_policy="impute_training_median", gating=False,
                applicable_context=("generic",), description="bad transform",
            )


# ---------------------------------------------------------------------------
# Drug adjudication


class TestDrugAdjudication(unittest.TestCase):
    def test_counts_and_hashes(self) -> None:
        self.assertEqual(len(registry.DRUG_TABLE.drugs), PINNED_COUNTS["drugs"])
        self.assertEqual(len(registry.DRUG_TABLE.adjudicated), PINNED_COUNTS["adjudicated_drugs"])
        self.assertEqual(len(registry.DRUG_TABLE.unadjudicated), PINNED_COUNTS["unadjudicated_drugs"])
        self.assertEqual(registry.DRUG_TABLE.drug_mapping_hash, DRUG_MAPPING_HASH)
        self.assertEqual(registry.DRUG_TABLE.digest, DRUG_TABLE_DIGEST)
        self.assertEqual(registry.MAPPING_HASH, MAPPING_HASH)

    def test_adjudicated_class_mapping(self) -> None:
        expected = {
            "SYN-RAF-1": ("raf_inhibitor", "erk_mapk_cascade", "RAF", "inhibition"),
            "SYN-MEK-1": ("mek_inhibitor", "erk_mapk_cascade", "MEK", "inhibition"),
            "SYN-PI3KA-1": ("pi3k_alpha_inhibitor", "pi3k_akt_pathway", "PI3K_ALPHA", "inhibition"),
            "SYN-CDK46-1": ("cdk4_6_inhibitor", "cdk4_6_rb1_pathway", "CDK46", "inhibition"),
            "SYN-TOP1-1": ("top1_poison", "dna_damage_apoptosis_pathway", "TOP1_POISON", "poison"),
            "SYN-TOP2-1": ("top2_poison", "dna_damage_apoptosis_pathway", "TOP2_POISON", "poison"),
            "SYN-BCL2-1": ("bcl2_inhibitor", "dna_damage_apoptosis_pathway", "BCL2", "inhibition"),
        }
        for canonical_id, value in expected.items():
            drug = registry.DRUG_MAP[canonical_id]
            with self.subTest(drug=canonical_id):
                self.assertEqual(drug.status, "ADJUDICATED")
                self.assertEqual(
                    (drug.drug_class, drug.module_id, drug.target_node, drug.action), value
                )
                self.assertFalse(drug.black_box)
        self.assertEqual(
            set(registry.DRUG_TABLE.adjudicated_ids), set(expected)
        )

    def test_unadjudicated_reasons(self) -> None:
        expected = {
            "SYN-PANCDK-1": {"pan_family_out_of_scope", "target_class_conflict"},
            "SYN-DUALPI3K-1": {"multi_target_unclosed_paths", "target_class_conflict"},
            "SYN-AKT-1": {"moa_not_declared"},
            "SYN-PI3KA-2": {"target_class_conflict"},
            "SYN-RAF-2": {"raf_dimer_mechanism_missing"},
            "SYN-TOPCAT-1": {"moa_not_declared"},
            "SYN-TOP1-2": {"dose_interval_out_of_range"},
            "SYN-RAF-3": {"action_sign_conflict"},
        }
        for canonical_id, reasons in expected.items():
            drug = registry.DRUG_MAP[canonical_id]
            with self.subTest(drug=canonical_id):
                self.assertEqual(drug.status, "UNADJUDICATED")
                self.assertEqual(set(drug.reasons), reasons)
        self.assertTrue(
            all(set(drug.reasons) <= registry.UNADJUDICATED_REASONS for drug in registry.DRUG_TABLE.unadjudicated)
        )

    def test_adjudicate_custom_annotations(self) -> None:
        annotation = registry._annotation(
            "SYN-RAF-9",
            "BRD-K9000099",
            "synthetic RAF",
            "RAF inhibitor",
            ("BRAF",),
            evidence_id="drug_raf_inhibitor_review",
        )
        drug = registry.adjudicate(annotation)
        self.assertEqual(drug.status, "ADJUDICATED")
        self.assertEqual(drug.target_node, "RAF")
        wrong_token = replace(annotation, moa="BRAF inhibitor")
        self.assertEqual(registry.adjudicate(wrong_token).status, "UNADJUDICATED")
        self.assertIn("moa_not_declared", registry.adjudicate(wrong_token).reasons)
        no_evidence = replace(annotation, evidence_id="drug_missing_review")
        self.assertIn("evidence_missing", registry.adjudicate(no_evidence).reasons)

    def test_no_black_box_flag(self) -> None:
        for drug in registry.DRUG_TABLE.drugs:
            self.assertFalse(drug.black_box)
        with self.assertRaises(ContractError) as caught:
            replace(registry.DRUG_MAP["SYN-RAF-1"], black_box=True)
        self.assertIn("E-EVIDENCE-001", _codes(caught))
        self.assertIn("black_box_prediction", registry.FORBIDDEN_CLAIMS)

    def test_table_rejects_inconsistent_mapping(self) -> None:
        annotation = registry._annotation(
            "SYN-MEK-9",
            "BRD-K9000098",
            "synthetic MEK",
            "MEK inhibitor",
            ("MAP2K1",),
            evidence_id="drug_mek_inhibitor_review",
        )
        drug = registry.adjudicate(annotation)
        self.assertTrue(drug.is_adjudicated)
        with self.assertRaises(ContractError):
            registry.DrugMappingTable(
                schema=registry.DRUG_MAPPING_SCHEMA,
                version="1.0.0",
                annotations=(annotation,),
                drugs=(drug,),
            )
        with self.assertRaises(ContractError):
            replace(registry.DRUG_MAP["SYN-MEK-1"], target_genes=("BRAF",))


# ---------------------------------------------------------------------------
# Completeness gate


class TestCompletenessGate(unittest.TestCase):
    def test_gate_report_counts(self) -> None:
        report = registry.evaluate_gate()
        self.assertTrue(report.ok)
        self.assertEqual(report.structural_reasons, ())
        self.assertEqual(report.graph_hash, GRAPH_HASH)
        self.assertEqual(report.evidence_hash, EVIDENCE_HASH)
        self.assertEqual(report.parameter_mask, PARAMETER_MASK)
        self.assertEqual(report.mapping_hash, MAPPING_HASH)
        self.assertEqual(len(report.module_audits), 4)
        self.assertTrue(all(audit.ok for audit in report.module_audits))
        self.assertEqual(len(report.decisions), 7 * 4 + 8)
        self.assertEqual(len(report.admitted), 23)
        self.assertEqual(len(report.refused), 5)
        self.assertEqual(len(report.unadjudicated), 8)
        self.assertEqual(report.closed_crosstalk_ids, ("erk_to_cyclin_d",))
        self.assertEqual(report.enabled_crosstalk_ids, ())
        for decision in report.unadjudicated:
            self.assertTrue(decision.topology_only)
            self.assertEqual(decision.readout_ids, ())

    def test_admitted_drugs_have_closed_paths_and_readouts(self) -> None:
        report = registry.evaluate_gate()
        readouts = {
            decision.drug_id: decision.readout_ids
            for decision in report.admitted
            if decision.cell_line_id == "ACH-900001"
        }
        self.assertEqual(readouts["SYN-RAF-1"], ("erk_proliferation_drive",))
        self.assertEqual(readouts["SYN-MEK-1"], ("erk_proliferation_drive",))
        self.assertEqual(readouts["SYN-PI3KA-1"], ("akt_survival_drive",))
        self.assertEqual(readouts["SYN-CDK46-1"], ("e2f_g1s_drive",))
        self.assertEqual(
            set(readouts["SYN-TOP1-1"]),
            {"dna_checkpoint_arrest", "dna_apoptotic_execution"},
        )
        self.assertEqual(
            set(readouts["SYN-TOP2-1"]),
            {"dna_checkpoint_arrest", "dna_apoptotic_execution"},
        )
        self.assertEqual(
            readouts["SYN-BCL2-1"], ("dna_apoptotic_execution",)
        )
        for decision in report.admitted:
            self.assertFalse(decision.topology_only)
            self.assertTrue(decision.zero_dose_consistent)
            self.assertFalse(decision.reasons)
            self.assertTrue(decision.evidence_ids)

    def test_missing_gating_input_refuses_only_affected_modules(self) -> None:
        report = registry.evaluate_gate()
        refused = {
            (decision.drug_id, decision.cell_line_id): decision
            for decision in report.refused
        }
        expected_refused = {
            ("SYN-PI3KA-1", "ACH-900004"),
            ("SYN-CDK46-1", "ACH-900004"),
            ("SYN-TOP1-1", "ACH-900004"),
            ("SYN-TOP2-1", "ACH-900004"),
            ("SYN-BCL2-1", "ACH-900004"),
        }
        self.assertEqual(set(refused), expected_refused)
        for decision in refused.values():
            self.assertEqual(decision.reasons, ("missing_gating_input",))
            self.assertTrue(decision.topology_only)
        erk_decisions = [
            decision
            for decision in report.admitted
            if decision.cell_line_id == "ACH-900004"
            and decision.drug_id in {"SYN-RAF-1", "SYN-MEK-1"}
        ]
        self.assertEqual(len(erk_decisions), 2)
        # Module-level refusal is independent: PI3K/CDK/DNA can fail while ERK passes.
        self.assertTrue(erk_decisions[0].module_id == "erk_mapk_cascade")

    def test_audit_drug_single_profile(self) -> None:
        profile = registry.PROFILE_MAP["ACH-900001"]
        for drug in registry.DRUG_TABLE.adjudicated:
            decision = registry.audit_drug(drug, profile=profile)
            with self.subTest(drug=drug.canonical_id):
                self.assertEqual(decision.status, "ADMITTED")
                self.assertTrue(decision.zero_dose_consistent)
        missing = registry.PROFILE_MAP["ACH-900004"]
        refused = registry.audit_drug("SYN-CDK46-1", profile=missing)
        self.assertEqual(refused.status, "REFUSED")
        self.assertIn("missing_gating_input", refused.reasons)

    def test_require_verified_evidence_refuses(self) -> None:
        report = registry.evaluate_gate(require_verified_evidence=True)
        self.assertEqual(len(report.admitted), 0)
        self.assertEqual(len(report.refused), 7 * 4)
        for decision in report.refused:
            self.assertIn("missing_verified_evidence", decision.reasons)

    def test_freeze_bundle(self) -> None:
        bundle = registry.freeze_bundle(TEST_SPLIT_HASH)
        self.assertEqual(bundle.graph_hash, GRAPH_HASH)
        self.assertEqual(bundle.evidence_hash, EVIDENCE_HASH)
        self.assertEqual(bundle.parameter_mask, PARAMETER_MASK)
        self.assertEqual(bundle.mapping_hash, MAPPING_HASH)
        self.assertEqual(bundle.split_hash, TEST_SPLIT_HASH)
        self.assertEqual(registry.verify_freeze(bundle), ())
        report = registry.evaluate_gate(freeze=bundle)
        self.assertTrue(report.ok)
        self.assertEqual(report.split_hash, TEST_SPLIT_HASH)
        self.assertTrue(all(decision.status != "REFUSED" for decision in report.admitted))
        tampered = replace(bundle, graph_hash="0" * 64)
        self.assertIn("freeze_mismatch", registry.verify_freeze(tampered))
        decision = registry.audit_drug(
            "SYN-RAF-1", profile=registry.PROFILE_MAP["ACH-900001"], freeze=tampered
        )
        self.assertEqual(decision.status, "REFUSED")
        self.assertIn("freeze_mismatch", decision.reasons)
        with self.assertRaises(ContractError):
            registry.freeze_bundle("not-a-split-hash")

    def test_unknown_parameter_refusal(self) -> None:
        erk = _module(stage_n.MODULE_ID)
        edge = replace(
            erk.edge_map["DUSP6_INHIBITS_ERK"], weight_parameter="unknown_gain"
        )
        custom_erk = replace(
            erk,
            edges=tuple(edge if item.edge_id == edge.edge_id else item for item in erk.edges),
        )
        custom_set = _custom_module_set(custom_erk)
        decision = registry.audit_drug(
            "SYN-RAF-1",
            profile=registry.PROFILE_MAP["ACH-900001"],
            module_set=custom_set,
        )
        self.assertEqual(decision.status, "REFUSED")
        self.assertIn("unknown_parameter", decision.reasons)
        self.assertTrue(decision.topology_only)

    def test_missing_cell_input_mapping_refusal(self) -> None:
        mappings = dict(registry.INPUT_MAPPING_MAP)
        del mappings["erk_egfr_expression_z"]
        decision = registry.audit_drug(
            "SYN-RAF-1",
            profile=registry.PROFILE_MAP["ACH-900001"],
            input_mappings=mappings,
        )
        self.assertEqual(decision.status, "REFUSED")
        self.assertIn("missing_cell_input_mapping", decision.reasons)

    def test_unreachable_readout_and_invalid_module_refusal(self) -> None:
        erk = _module(stage_n.MODULE_ID)
        readout = replace(erk.readout_map["erk_proliferation_drive"], nodes=("EGFR",))
        custom_erk = replace(erk, readouts=(readout,))
        custom_set = _custom_module_set(custom_erk)
        decision = registry.audit_drug(
            "SYN-RAF-1",
            profile=registry.PROFILE_MAP["ACH-900001"],
            module_set=custom_set,
        )
        self.assertEqual(decision.status, "REFUSED")
        self.assertIn("target_unreachable_readout", decision.reasons)
        self.assertIn("module_graph_invalid", decision.reasons)

    def test_refused_decision_cannot_carry_a_score(self) -> None:
        with self.assertRaises(ContractError) as caught:
            registry.AdmissionDecision(
                drug_id="SYN-RAF-1",
                cell_line_id="ACH-900001",
                status="REFUSED",
                module_id="erk_mapk_cascade",
                target_node="RAF",
                reasons=("missing_gating_input",),
                readout_ids=(),
                evidence_ids=(),
                imputed_inputs=(),
                zero_dose_consistent=True,
                topology_only=False,
            )
        self.assertIn("E-EVIDENCE-001", _codes(caught))

    def test_no_response_columns_read(self) -> None:
        manifest = _read_json(FIXTURES / "manifest.json")
        semantics = manifest["semantics"]
        self.assertFalse(semantics["response_columns_read"])
        self.assertFalse(semantics["parameters_fitted"])
        self.assertFalse(semantics["scale_reestimated"])
        self.assertEqual(semantics["evidence_resolution"], "unresolved_design_pointer")


# ---------------------------------------------------------------------------
# Crosstalk closure


class TestCrosstalk(unittest.TestCase):
    def test_candidates_default_off(self) -> None:
        self.assertEqual(len(graph.CROSSTALK_CANDIDATES), PINNED_COUNTS["crosstalk_candidates"])
        self.assertEqual(graph.MODULE_SET.enabled_crosstalk, ())
        self.assertEqual(
            tuple(candidate.candidate_id for candidate in graph.MODULE_SET.closed_crosstalk),
            ("erk_to_cyclin_d",),
        )
        candidate = graph.CROSSTALK_CANDIDATES[0]
        self.assertFalse(candidate.enabled)
        self.assertFalse(candidate.evidence_verified)
        self.assertEqual(candidate.source_module, "erk_mapk_cascade")
        self.assertEqual(candidate.target_module, "cdk4_6_rb1_pathway")
        self.assertEqual((candidate.source_node, candidate.target_node), ("ERK", "CYCLIN_D"))
        self.assertEqual(candidate.context, "tissue_context_required")
        self.assertEqual(graph.MODULE_SET.digest, MODULE_SET_DIGEST)

    def test_policy_is_frozen(self) -> None:
        policy = graph.MODULE_SET.crosstalk_policy
        self.assertTrue(policy.default_off)
        self.assertTrue(policy.requires_evidence)
        self.assertTrue(policy.requires_preregistered_comparison)
        self.assertFalse(policy.allows_coexpression_only)
        self.assertTrue(policy.requires_module_isolation_negative_control)
        self.assertEqual(graph.audit_module_set(graph.MODULE_SET).enabled_crosstalk_ids, ())

    def test_enabling_without_verified_evidence_rejected(self) -> None:
        candidate = graph.CROSSTALK_CANDIDATES[0]
        with self.assertRaises(ContractError) as caught:
            replace(candidate, enabled=True)
        self.assertIn("E-EVIDENCE-001", _codes(caught))
        with self.assertRaises(ContractError) as caught:
            replace(graph.MODULE_SET, crosstalk_candidates=(replace(candidate, enabled=True, evidence_verified=True),))
        self.assertIn("E-EVIDENCE-001", _codes(caught))

    def test_crosstalk_evidence_resolves(self) -> None:
        candidate = graph.CROSSTALK_CANDIDATES[0]
        record = graph.EVIDENCE_MAP[candidate.evidence_id]
        self.assertEqual(record.resolution, "design_pointer")
        self.assertFalse(record.verified)


# ---------------------------------------------------------------------------
# Offline and no-black-box scope


class TestOfflineAndScope(unittest.TestCase):
    @staticmethod
    def _imports(module_path: Path) -> set[str]:
        tree = ast.parse(module_path.read_text(encoding="utf-8"))
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
        return imports

    def test_no_network_imports(self) -> None:
        for module_path in (GRAPH_MODULE_PATH, REGISTRY_MODULE_PATH):
            with self.subTest(module=module_path.name):
                imports = self._imports(module_path)
                self.assertFalse(imports & FORBIDDEN_NETWORK_MODULES, imports)

    def test_no_fitting_or_prediction_api(self) -> None:
        for module in (graph, registry):
            names = {name for name in dir(module) if not name.startswith("_")}
            for name in names:
                for prefix in FORBIDDEN_FIT_PREFIXES:
                    self.assertFalse(name.startswith(prefix), f"{module.__name__}.{name}")

    def test_loading_uses_no_socket(self) -> None:
        def blocked(*args, **kwargs):
            raise AssertionError("Stage O-2 opened a network connection")

        with mock.patch("socket.socket", side_effect=blocked), mock.patch(
            "socket.create_connection", side_effect=blocked
        ), mock.patch("urllib.request.urlopen", side_effect=blocked):
            registry.load_fixture()
            registry.evaluate_gate()

    def test_no_black_box_scope(self) -> None:
        scope = graph.MODULE_SET.scope
        self.assertFalse(scope.black_box)
        self.assertFalse(scope.network_access)
        self.assertFalse(scope.per_cell_free_parameters)
        self.assertTrue(graph.ERK_MODULE.scope_exclusions)
        self.assertIn("black_box_prediction", registry.FORBIDDEN_CLAIMS)
        for module in graph.MODULES:
            for node in module.nodes:
                self.assertFalse(getattr(node, "black_box", False))

    def test_hashes_are_deterministic(self) -> None:
        first = (
            graph.MODULE_SET.graph_hash,
            graph.MODULE_SET.evidence_hash,
            registry.PARAMETER_REGISTRY.mask_hash,
            registry.MAPPING_HASH,
        )
        second = (
            graph.MODULE_SET.graph_hash,
            graph.MODULE_SET.evidence_hash,
            registry.PARAMETER_REGISTRY.mask_hash,
            registry.MAPPING_HASH,
        )
        self.assertEqual(first, second)
        self.assertEqual(registry.freeze_bundle(TEST_SPLIT_HASH).freeze_hash, registry.freeze_bundle(TEST_SPLIT_HASH).freeze_hash)


if __name__ == "__main__":
    unittest.main()
