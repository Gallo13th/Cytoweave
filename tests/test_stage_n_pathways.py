"""Stage N-1 ERK pathway module, parameter registry and feature tests.

The tests pin the properties ``docs/design/stage-n-erk-mechanistic.md`` §2-§3
and ``docs/reports/stage-n-n0-data-audit.md`` §3-§5 require from N-1:

* the frozen ERK module has exactly the six declared nodes, the five activation
  edges and the single negative feedback edge ``DUSP6 -| ERK``; the positive
  backbone is acyclic, deterministic and immutable;
* the parameter registry declares every parameter with unit/role/fixed-vs-fit/
  bounds/provenance, keeps kinetics and activity coefficients as fit parameters,
  fixes only the declared first-version link choices, and carries **no
  fabricated citation**;
* hotspot mapping is frozen (BRAF/KRAS/NRAS codons plus enumerated variants),
  non-hotspot and non-module mutations never enter the feature, and mutation
  absence means ``not_called_mutated``;
* expression z-scores use the declared cohort population standard deviation,
  never zero-fill a missing value, and missing/zero-variance semantics are
  explicit; optional copy number is carried but not used by the v1 link;
* ``pathway_activity`` evaluates the design §3 declared link with global
  coefficients only, records every contribution and every imputed missing
  expression term, and rejects a non-zero BRAF expression coefficient;
* the committed fixture is self-authored deterministic CC0 data with pinned
  bytes/digests; loaders are offline, write nothing and reject silent drift;
* the declared scope markers are ``steady_state_auc_link=True``,
  ``time_resolved=False``, ``black_box=False`` and no per-cell free parameters.

All negative cases operate on throw-away fixture copies or directly constructed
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


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_n_data" / "pathways"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_n_pathways.py"

#: Pinned byte digests of the committed self-authored fixture.  A deliberate
#: regeneration must update these pins in the same change; silent drift fails.
PINNED_DIGESTS = {
    "README.md": "40d503b17a9fe52de20e017c22275b3d229b648a42db98402d5dc03a80319e5a",
    "activity_coefficients.tsv": "da9b576fbe80fa6b0107c777b8eaf4075bd3f5f9bdb643956929b98f77a3eb13",
    "cell_lines.tsv": "57176a69d7aeabdef6121014be87238cedc92d8de8227e78df588628be8346de",
    "copy_number.tsv": "1bae0fa6219df2cad6ccfc6204dc30e5913f4c0e87c88862611cfe075ac6a62a",
    "expression.tsv": "4d3946e1149d0bec44f498a20945cfbdf0b8ec90a5afe98107af8b2aa1bb4ba1",
    "manifest.json": "63a324227ea79ab671760e1d2418adb8cbb1318bb10ee059340110f8484d60da",
    "mutations.tsv": "4c0a023e79a883bfcc8ff89cacf07d0c0ff2a7c0cf2101d95ce47d15e64ece3a",
    "pathway_edges.tsv": "77017078f8640692875d977c18da7904fb6e4c2690c0a6ff4614ba76d540c0c9",
    "pathway_nodes.tsv": "cba276eeecb17f1130d9fcf1089b25535a04b7e45fd247fcf1800cdb725e310a",
    "pathway_parameters.tsv": "661272a8ea4178696761a89255d5c83fb5123a49e5aba40b1b292e1805072ab7",
}
CONTENT_DIGEST = "9f5f93521c6bcaeae3299b1b4ecfb22c6d14cfa1c13bfce7c5da00eb8c9e75de"
SNAPSHOT_DIGEST = "becedc0ffaf1b4e687d39d3500d71fc539814ac7d9ca0464c2d0a436165c36d9"
MODULE_DIGEST = "b5c03859b56538baa49a9d9944ca80e9859e28256f31517f9f547b4c657b24e0"
REGISTRY_DIGEST = "64b580b520b0d5bcf4b2cf93949979c15ebeb916de739514a197965714445c38"

PINNED_COUNTS = {
    "activity_coefficients": 11,
    "cell_lines": 10,
    "copy_number_missing": 1,
    "copy_number_rows": 70,
    "expression_missing": 1,
    "expression_rows": 70,
    "hotspot_mutations": 8,
    "mutations": 10,
    "non_hotspot_mutations": 2,
    "parameters": 20,
    "pathway_edges": 6,
    "pathway_nodes": 6,
}

FORBIDDEN_NETWORK_MODULES = frozenset(
    {"socket", "urllib", "http", "requests", "ftplib", "smtplib", "ssl", "aiohttp", "httpx"}
)
FORBIDDEN_FIT_PREFIXES = ("fit", "predict", "train", "calibrate")


# ---------------------------------------------------------------------------
# Helpers


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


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
    target = destination / "pathways"
    shutil.copytree(FIXTURES, target)
    return target


def _resync_member(root: Path, name: str, raw: bytes) -> None:
    """Update one throw-away manifest member after a deliberate edit."""

    manifest = _read_json(root / "manifest.json")
    for member in manifest["files"]:
        if member["path"] != name:
            continue
        member["bytes"] = len(raw)
        member["sha256"] = _sha256_bytes(raw)
        if name.endswith(".tsv"):
            lines = raw.decode("utf-8").rstrip("\n").split("\n")
            member["rows"] = len(lines) - 1
            member["columns"] = lines[0].split("\t")
        _write_json(root / "manifest.json", manifest)
        return
    raise AssertionError(f"undeclared member {name}")


def _profiles(ids: tuple[str, ...]) -> tuple[stage_n.CellLineProfile, ...]:
    return tuple(
        stage_n.CellLineProfile(
            depmap_id=cell_id,
            ccle_name=f"SYN_{cell_id}",
            tissue="synthetic",
            lineage="synthetic",
        )
        for cell_id in ids
    )


_IDS3 = ("ACH-000001", "ACH-000002", "ACH-000003")


def _expression_grid(
    values: dict[str, tuple[float | None, ...]]
) -> tuple[stage_n.ExpressionRecord, ...]:
    return tuple(
        stage_n.ExpressionRecord(
            cell_line=cell_id,
            gene=gene,
            log2_expression=values[gene][position],
        )
        for position, cell_id in enumerate(_IDS3)
        for gene in stage_n.EXPRESSION_GENES
    )


def _copy_number_grid(
    value: float | None,
) -> tuple[stage_n.CopyNumberRecord, ...]:
    return tuple(
        stage_n.CopyNumberRecord(cell_line=cell_id, gene=gene, copy_number=value)
        for cell_id in _IDS3
        for gene in stage_n.COPY_NUMBER_GENES
    )


def _fixture_feature(depmap_id: str) -> stage_n.CellLineFeatures:
    dataset = stage_n.load_feature_fixture()
    return dataset.requirement(depmap_id)


class TestFixturePins(unittest.TestCase):
    def test_committed_fixture_file_digests(self) -> None:
        for name, expected in PINNED_DIGESTS.items():
            with self.subTest(name=name):
                self.assertEqual(_sha256_path(FIXTURES / name), expected)

    def test_manifest_identity_and_counts(self) -> None:
        manifest = _read_json(FIXTURES / "manifest.json")
        self.assertEqual(manifest["schema"], stage_n.FIXTURE_SCHEMA)
        self.assertEqual(manifest["fixture_id"], stage_n.FIXTURE_ID)
        self.assertEqual(manifest["fixture_version"], stage_n.FIXTURE_VERSION)
        self.assertFalse(manifest["network_used"])
        self.assertFalse(manifest["real_data"])
        self.assertEqual(manifest["license"], "CC0-1.0")
        self.assertEqual(manifest["content_digest"], CONTENT_DIGEST)
        self.assertEqual(manifest["counts"], PINNED_COUNTS)
        self.assertEqual(len(manifest["files"]), 9)

    def test_loader_returns_pinned_digests_and_counts(self) -> None:
        dataset = stage_n.load_feature_fixture()
        self.assertEqual(dataset.content_digest, CONTENT_DIGEST)
        self.assertEqual(len(dataset.cell_lines), PINNED_COUNTS["cell_lines"])
        self.assertEqual(dataset.mutation_count, PINNED_COUNTS["mutations"])
        self.assertEqual(
            dataset.hotspot_mutation_count, PINNED_COUNTS["hotspot_mutations"]
        )
        self.assertTrue(dataset.fixture_manifest_digest)
        self.assertEqual(
            _sha256_path(FIXTURES / "manifest.json"), dataset.fixture_manifest_digest
        )
        snapshot = stage_n.load_fixture_snapshot()
        self.assertEqual(snapshot.digest, SNAPSHOT_DIGEST)
        self.assertEqual(snapshot.manifest_digest, dataset.fixture_manifest_digest)
        self.assertEqual(stage_n.PATHWAY_MODULE.digest, MODULE_DIGEST)
        self.assertEqual(stage_n.PARAMETER_REGISTRY.digest, REGISTRY_DIGEST)

    def test_expected_digest_mismatch_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_n.load_feature_fixture(expected_digest="0" * 64)
        self.assertIn("E-REF-001", _codes(caught))

    def test_loader_writes_nothing(self) -> None:
        before = {name: _sha256_path(FIXTURES / name) for name in PINNED_DIGESTS}
        stage_n.load_feature_fixture()
        stage_n.load_fixture_snapshot()
        after = {name: _sha256_path(FIXTURES / name) for name in PINNED_DIGESTS}
        self.assertEqual(before, after)

    def test_committed_fixture_matches_writer(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            target = Path(raw) / "pathways"
            stage_n.write_synthetic_fixture(target)
            for name in [*PINNED_DIGESTS, "manifest.json"]:
                with self.subTest(name=name):
                    self.assertEqual((target / name).read_bytes(), (FIXTURES / name).read_bytes())

    def test_writer_requires_force_on_non_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            target = Path(raw) / "pathways"
            target.mkdir()
            (target / "junk.txt").write_bytes(b"junk")
            with self.assertRaises(ContractError) as caught:
                stage_n.write_synthetic_fixture(target)
            self.assertIn("E-SCHEMA-001", _codes(caught))
            stage_n.write_synthetic_fixture(target, force=True)
            self.assertTrue((target / "manifest.json").is_file())

    def test_tampered_member_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = _copy_fixture(Path(raw))
            path = root / "expression.tsv"
            path.write_bytes(path.read_bytes() + b"tamper\n")
            with self.assertRaises(ContractError) as caught:
                stage_n.load_feature_fixture(root)
            self.assertIn("E-REF-001", _codes(caught))

    def test_manifest_count_tamper_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = _copy_fixture(Path(raw))
            manifest = _read_json(root / "manifest.json")
            manifest["counts"]["cell_lines"] = 11
            _write_json(root / "manifest.json", manifest)
            with self.assertRaises(ContractError) as caught:
                stage_n.load_feature_fixture(root)
            self.assertIn("E-REF-001", _codes(caught))

    def test_manifest_unknown_key_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = _copy_fixture(Path(raw))
            manifest = _read_json(root / "manifest.json")
            manifest["unexpected"] = True
            _write_json(root / "manifest.json", manifest)
            with self.assertRaises(ContractError) as caught:
                stage_n.load_feature_fixture(root)
            self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_manifest_real_data_flag_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = _copy_fixture(Path(raw))
            manifest = _read_json(root / "manifest.json")
            manifest["real_data"] = True
            _write_json(root / "manifest.json", manifest)
            with self.assertRaises(ContractError) as caught:
                stage_n.load_feature_fixture(root)
            self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_snapshot_drift_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = _copy_fixture(Path(raw))
            path = root / "pathway_edges.tsv"
            lines = path.read_text(encoding="utf-8").rstrip("\n").split("\n")
            header = lines[0].split("\t")
            row = lines[1].split("\t")
            row[header.index("mechanism")] = "drifted mechanism"
            lines[1] = "\t".join(row)
            raw_bytes = ("\n".join(lines) + "\n").encode("utf-8")
            path.write_bytes(raw_bytes)
            _resync_member(root, "pathway_edges.tsv", raw_bytes)
            with self.assertRaises(ContractError) as caught:
                stage_n.load_fixture_snapshot(root)
            self.assertIn("E-REF-001", _codes(caught))


class TestPathwayStructure(unittest.TestCase):
    def test_node_set_and_members(self) -> None:
        self.assertEqual(stage_n.PATHWAY_MODULE.node_ids, stage_n.NODE_IDS)
        expected = {
            "EGFR": ("EGFR",),
            "RAS_GTP": ("KRAS", "NRAS"),
            "RAF": ("BRAF", "RAF1"),
            "MEK": ("MAP2K1", "MAP2K2"),
            "ERK": ("MAPK1", "MAPK3"),
            "DUSP6": ("DUSP6",),
        }
        for node in stage_n.PATHWAY_MODULE.nodes:
            self.assertEqual(node.member_genes, expected[node.node_id])

    def test_edge_set_and_signs(self) -> None:
        declared = tuple(
            (edge.edge_id, edge.source, edge.target, edge.sign, edge.effect, edge.is_feedback)
            for edge in stage_n.PATHWAY_MODULE.edges
        )
        self.assertEqual(declared, stage_n.ERK_EDGE_SPECIFICATIONS)
        self.assertEqual(len(stage_n.PATHWAY_MODULE.activation_edges), 5)
        self.assertEqual(len(stage_n.PATHWAY_MODULE.feedback_edges), 1)
        feedback = stage_n.PATHWAY_MODULE.feedback_edges[0]
        self.assertEqual((feedback.source, feedback.target, feedback.sign), ("DUSP6", "ERK", -1))

    def test_activation_backbone_is_acyclic_and_ordered(self) -> None:
        self.assertEqual(
            stage_n.PATHWAY_MODULE.activation_order(),
            ("EGFR", "RAS_GTP", "RAF", "MEK", "ERK", "DUSP6"),
        )
        for node in stage_n.PATHWAY_MODULE.nodes:
            self.assertNotIn(node.node_id, stage_n.PATHWAY_MODULE.downstream(node.node_id))

    def test_downstream_and_upstream(self) -> None:
        module = stage_n.PATHWAY_MODULE
        self.assertEqual(module.downstream("EGFR"), ("RAS_GTP", "RAF", "MEK", "ERK", "DUSP6"))
        self.assertEqual(module.upstream("ERK"), ("EGFR", "RAS_GTP", "RAF", "MEK"))
        self.assertEqual(module.upstream("ERK", include_feedback=True)[0], "EGFR")
        self.assertIn("DUSP6", module.upstream("ERK", include_feedback=True))
        with self.assertRaises(ContractError):
            module.downstream("UNKNOWN")

    def test_scope_markers(self) -> None:
        scope = stage_n.PATHWAY_MODULE.scope
        self.assertTrue(scope.steady_state_auc_link)
        self.assertFalse(scope.time_resolved)
        self.assertFalse(scope.black_box)
        self.assertFalse(scope.per_cell_line_free_parameters)
        self.assertFalse(scope.uses_copy_number)
        self.assertEqual(
            scope.to_dict(),
            {
                "steady_state_auc_link": True,
                "time_resolved": False,
                "black_box": False,
                "per_cell_line_free_parameters": False,
                "uses_copy_number": False,
                "causal_claims": False,
                "clinical_claims": False,
                "absolute_concentration_claims": False,
            },
        )

    def test_scope_widening_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            replace(stage_n.PATHWAY_MODULE.scope, time_resolved=True)
        self.assertIn("E-EVIDENCE-001", _codes(caught))

    def test_objects_are_frozen(self) -> None:
        node = stage_n.PATHWAY_MODULE.nodes[0]
        with self.assertRaises(FrozenInstanceError):
            node.label = "changed"  # type: ignore[misc]
        scope = stage_n.PATHWAY_MODULE.scope
        with self.assertRaises(FrozenInstanceError):
            scope.time_resolved = True  # type: ignore[misc]

    def test_invalid_structure_rejected(self) -> None:
        module = stage_n.PATHWAY_MODULE
        with self.assertRaises(ContractError):
            replace(module, nodes=module.nodes[:-1])
        with self.assertRaises(ContractError) as caught:
            replace(module, edges=module.activation_edges)
        self.assertIn("E-SCHEMA-001", _codes(caught))
        duplicate_edge = replace(module.edges[0], edge_id="MEK_ACTIVATES_ERK")
        with self.assertRaises(ContractError) as caught:
            replace(module, edges=(*module.edges[:-1], duplicate_edge))
        self.assertIn("E-MAP-001", _codes(caught))

    def test_invalid_edge_sign_and_feedback_rejected(self) -> None:
        edge = stage_n.PATHWAY_MODULE.edges[0]
        with self.assertRaises(ContractError) as caught:
            replace(edge, sign=-1)
        self.assertIn("E-SCHEMA-001", _codes(caught))
        with self.assertRaises(ContractError):
            replace(edge, is_feedback=True)
        with self.assertRaises(ContractError):
            replace(edge, target=edge.source)

    def test_module_digest_deterministic(self) -> None:
        dataset = stage_n.load_feature_fixture()
        first = stage_n.pathway_activity(
            dataset.features[0], stage_n.EXAMPLE_ACTIVITY_COEFFICIENTS
        )
        second = stage_n.pathway_activity(
            dataset.features[0], stage_n.EXAMPLE_ACTIVITY_COEFFICIENTS
        )
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(stage_n.PATHWAY_MODULE.digest, MODULE_DIGEST)


class TestParameterRegistry(unittest.TestCase):
    def test_declared_registry_contents(self) -> None:
        registry = stage_n.PARAMETER_REGISTRY
        self.assertEqual(len(registry.parameters), 20)
        self.assertEqual(registry.names, stage_n.PARAMETER_REGISTRY.names)
        self.assertEqual(len(set(registry.names)), len(registry.names))
        self.assertEqual(
            set(registry.names),
            {
                "k_egfr_ras",
                "k_ras_raf",
                "k_raf_mek",
                "k_mek_erk",
                "k_erk_dusp6",
                "k_dusp6_erk",
                "b_intercept",
                "b_BRAF_mut",
                "b_KRAS_mut",
                "b_NRAS_mut",
                "b_EGFR_z",
                "b_RAF1_z",
                "b_MAP2K1_z",
                "b_MAPK1_z",
                "b_MAPK3_z",
                "b_DUSP6_z",
                "b_BRAF_z",
                "drug_offset_a",
                "drug_log_potency",
                "auc_link_slope",
            },
        )
        self.assertEqual(registry.digest, REGISTRY_DIGEST)

    def test_fixed_vs_fit_constraints(self) -> None:
        registry = stage_n.PARAMETER_REGISTRY
        for name in stage_n.KINETIC_PARAMETERS + (stage_n.FEEDBACK_PARAMETER,):
            spec = registry.by_name(name)
            self.assertTrue(spec.is_fit, name)
            self.assertEqual(spec.unit, "1/min")
            self.assertIsNone(spec.default_value)
            self.assertIsNotNone(spec.bounds)
        braf_z = registry.by_name(stage_n.EXPRESSION_COEFFICIENT_PARAMETERS["BRAF"])
        self.assertTrue(braf_z.fixed)
        self.assertEqual(braf_z.default_value, 0.0)
        self.assertEqual(braf_z.role, "activity_coefficient")
        slope = registry.by_name(stage_n.AUC_LINK_SLOPE_PARAMETER)
        self.assertTrue(slope.fixed)
        self.assertEqual(slope.default_value, 1.0)
        for spec in registry.fit_parameters:
            assert spec.bounds is not None
            self.assertLess(spec.bounds[0], spec.bounds[1])

    def test_role_units_match(self) -> None:
        for spec in stage_n.PARAMETER_REGISTRY.parameters:
            self.assertEqual(spec.unit, stage_n.ROLE_UNITS[spec.role])

    def test_no_fabricated_citations(self) -> None:
        for spec in stage_n.PARAMETER_REGISTRY.parameters:
            self.assertIsNone(spec.provenance.citation, spec.name)
            self.assertFalse(spec.provenance.verified, spec.name)
            self.assertIn(
                spec.provenance.kind,
                {"design_declaration", "fit_specification"},
                spec.name,
            )
            self.assertTrue(spec.provenance.reference)

    def test_invalid_parameter_specs_rejected(self) -> None:
        fit = stage_n.ParameterProvenance(
            kind="fit_specification", reference="declared fit"
        )
        fixed = stage_n.ParameterProvenance(
            kind="design_declaration", reference="declared fixed"
        )
        with self.assertRaises(ContractError):
            stage_n.ParameterSpec("p", "meters", "kinetic", False, None, (0.0, 1.0), fit)
        with self.assertRaises(ContractError):
            stage_n.ParameterSpec("p", "1/min", "kinetic", True, None, None, fixed)
        with self.assertRaises(ContractError):
            stage_n.ParameterSpec("p", "1/min", "kinetic", False, 1.0, (0.0, 1.0), fit)
        with self.assertRaises(ContractError):
            stage_n.ParameterSpec("p", "1/min", "kinetic", False, None, None, fit)
        with self.assertRaises(ContractError):
            stage_n.ParameterSpec("p", "1/min", "kinetic", False, None, (1.0, 0.0), fit)
        with self.assertRaises(ContractError):
            stage_n.ParameterSpec("P", "1/min", "kinetic", False, None, (0.0, 1.0), fit)
        with self.assertRaises(ContractError):
            stage_n.ParameterSpec("p", "1/min", "nonsense", False, None, (0.0, 1.0), fit)

    def test_unverified_or_misplaced_citation_rejected(self) -> None:
        with self.assertRaises(ContractError):
            stage_n.ParameterProvenance(
                kind="literature_value", reference="paper", verified=False
            )
        with self.assertRaises(ContractError):
            stage_n.ParameterProvenance(
                kind="design_declaration",
                reference="design",
                verified=True,
                citation="PMID:12345678",
            )
        with self.assertRaises(ContractError):
            stage_n.ParameterProvenance(
                kind="literature_value",
                reference="paper",
                verified=True,
                citation="not-a-citation",
            )
        verified = stage_n.ParameterProvenance(
            kind="literature_value",
            reference="paper",
            verified=True,
            citation="PMID:12345678",
        )
        spec = stage_n.ParameterSpec(
            name="k_lit",
            unit="1/min",
            role="kinetic",
            fixed=True,
            default_value=0.5,
            bounds=None,
            provenance=verified,
        )
        self.assertTrue(spec.fixed)

        with self.assertRaises(ContractError):
            stage_n.ParameterRegistry(
                schema="wrong",
                version="1",
                parameters=stage_n.PARAMETER_REGISTRY.parameters,
            )
        with self.assertRaises(ContractError) as caught:
            stage_n.ParameterRegistry(
                schema=stage_n.PARAMETER_REGISTRY_SCHEMA,
                version="1",
                parameters=(
                    stage_n.PARAMETER_REGISTRY.parameters[0],
                    stage_n.PARAMETER_REGISTRY.parameters[0],
                ),
            )
        self.assertIn("E-MAP-001", _codes(caught))


class TestHotspotMapping(unittest.TestCase):
    def test_hotspot_variants_true(self) -> None:
        positives = (
            ("BRAF", "p.V600E"),
            ("BRAF", "V600K"),
            ("BRAF", "p.V600R"),
            ("BRAF", "p.G469A"),
            ("BRAF", "p.K601E"),
            ("KRAS", "p.G12D"),
            ("KRAS", "p.G12C"),
            ("KRAS", "p.G13C"),
            ("KRAS", "p.Q61R"),
            ("KRAS", "p.A146T"),
            ("KRAS", "p.K117N"),
            ("NRAS", "p.Q61K"),
            ("NRAS", "p.G12V"),
            ("NRAS", "p.G13D"),
            ("NRAS", "p.A146T"),
        )
        for gene, change in positives:
            with self.subTest(gene=gene, change=change):
                self.assertTrue(stage_n.is_hotspot_variant(gene, change))

    def test_hotspot_variants_false(self) -> None:
        negatives = (
            ("KRAS", "p.A59T"),
            ("BRAF", "p.D594G"),
            ("TP53", "p.R175H"),
            ("EGFR", "p.L858R"),
            ("KRAS", "p.G12fs"),
            ("KRAS", "p.G12*"),
            ("BRAF", "p.V600del"),
            ("BRAF", ""),
            ("KRAS", "V600"),
            ("KRAS", "p.G12Dextra"),
            ("KRAS", "p.v600e"),
        )
        for gene, change in negatives:
            with self.subTest(gene=gene, change=change):
                self.assertFalse(stage_n.is_hotspot_variant(gene, change))

    def test_parse_protein_change(self) -> None:
        self.assertEqual(stage_n.parse_protein_change("p.V600E"), ("V", 600, "E"))
        self.assertEqual(stage_n.parse_protein_change("G12D"), ("G", 12, "D"))
        self.assertIsNone(stage_n.parse_protein_change("p.G12fs"))
        self.assertIsNone(stage_n.parse_protein_change(None))

    def test_declared_hotspot_must_match_registry(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_n.MutationRecord(
                cell_line="ACH-000001",
                gene="KRAS",
                protein_change="p.A59T",
                variant_classification="Missense_Mutation",
                declared_hotspot=True,
            )
        self.assertIn("E-EVIDENCE-001", _codes(caught))
        record = stage_n.MutationRecord(
            cell_line="ACH-000001",
            gene="KRAS",
            protein_change="p.A59T",
            variant_classification="Missense_Mutation",
            declared_hotspot=False,
        )
        self.assertFalse(record.is_hotspot)

    def test_fixture_mutation_rows_pinned(self) -> None:
        records = stage_n._fixture_records()[1]
        self.assertEqual(len(records), PINNED_COUNTS["mutations"])
        self.assertEqual(
            sum(record.is_hotspot for record in records),
            PINNED_COUNTS["hotspot_mutations"],
        )
        non_hotspot = [record for record in records if not record.is_hotspot]
        self.assertEqual(len(non_hotspot), PINNED_COUNTS["non_hotspot_mutations"])
        self.assertIn(("ACH-000006", "KRAS", "p.A59T"), {
            (record.cell_line, record.gene, record.protein_change) for record in non_hotspot
        })


class TestCellLineFeatures(unittest.TestCase):
    def test_fixture_features_mapping(self) -> None:
        dataset = stage_n.load_feature_fixture()
        self.assertEqual(dataset.cell_line_ids, tuple(sorted(dataset.cell_line_ids)))
        expected_hotspots = {
            "ACH-000001": frozenset({"BRAF"}),
            "ACH-000002": frozenset({"KRAS"}),
            "ACH-000003": frozenset({"NRAS"}),
            "ACH-000004": frozenset({"BRAF"}),
            "ACH-000005": frozenset({"KRAS", "NRAS"}),
            "ACH-000006": frozenset(),
            "ACH-000007": frozenset({"BRAF"}),
            "ACH-000008": frozenset(),
            "ACH-000009": frozenset(),
            "ACH-000010": frozenset({"KRAS"}),
        }
        for feature in dataset.features:
            self.assertEqual(feature.hotspot_genes, expected_hotspots[feature.depmap_id])
            self.assertEqual(tuple(feature.expression_z), stage_n.EXPRESSION_GENES)
            self.assertEqual(tuple(feature.copy_number), stage_n.COPY_NUMBER_GENES)
        self.assertEqual(dataset.features[3].missing_expression, ("DUSP6",))
        self.assertEqual(dataset.features[5].missing_copy_number, ("MAPK3",))
        self.assertEqual(dataset.mutation_absence_semantics, "not_called_mutated")

    def test_fixture_cell_lines_are_synthetic(self) -> None:
        self.assertTrue(all(profile.depmap_id.startswith("ACH-") for profile in stage_n.load_feature_fixture().cell_lines))

    def test_zscore_rule(self) -> None:
        values = {
            "EGFR": (1.0, 2.0, 3.0),
            "BRAF": (2.0, 2.5, 3.5),
            "RAF1": (0.5, 1.5, 2.5),
            "MAP2K1": (1.2, 1.4, 1.7),
            "MAPK1": (4.0, 4.5, 5.0),
            "MAPK3": (3.0, 3.2, 3.4),
            "DUSP6": (2.2, 2.4, 2.6),
        }
        records = _expression_grid(values)
        scores = stage_n.compute_expression_zscores(_profiles(_IDS3), records)
        for gene in stage_n.EXPRESSION_GENES:
            observed = [scores[cell_id][gene] for cell_id in _IDS3]
            self.assertAlmostEqual(math.fsum(observed), 0.0, places=12)
            variance = math.fsum(value**2 for value in observed) / len(observed)
            self.assertAlmostEqual(variance, 1.0, places=12)

    def test_zscore_affine_invariance(self) -> None:
        values = {
            "EGFR": (1.0, 2.0, 3.0),
            "BRAF": (2.0, 2.5, 3.5),
            "RAF1": (0.5, 1.5, 2.5),
            "MAP2K1": (1.2, 1.4, 1.7),
            "MAPK1": (4.0, 4.5, 5.0),
            "MAPK3": (3.0, 3.2, 3.4),
            "DUSP6": (2.2, 2.4, 2.6),
        }
        original = stage_n.compute_expression_zscores(
            _profiles(_IDS3), _expression_grid(values)
        )
        transformed_values = {
            gene: tuple(None if value is None else 2.0 * value + 5.0 for value in per_cell)
            for gene, per_cell in values.items()
        }
        transformed = stage_n.compute_expression_zscores(
            _profiles(_IDS3), _expression_grid(transformed_values)
        )
        for cell_id in _IDS3:
            for gene in stage_n.EXPRESSION_GENES:
                self.assertAlmostEqual(
                    original[cell_id][gene], transformed[cell_id][gene], places=12
                )

    def test_missing_value_is_not_zero_filled(self) -> None:
        values = {
            "EGFR": (1.0, None, 3.0),
            "BRAF": (2.0, 2.5, 3.5),
            "RAF1": (0.5, 1.5, 2.5),
            "MAP2K1": (1.2, 1.4, 1.7),
            "MAPK1": (4.0, 4.5, 5.0),
            "MAPK3": (3.0, 3.2, 3.4),
            "DUSP6": (2.2, 2.4, 2.6),
        }
        scores = stage_n.compute_expression_zscores(
            _profiles(_IDS3), _expression_grid(values)
        )
        self.assertIsNone(scores["ACH-000002"]["EGFR"])
        observed = [scores[cell_id]["EGFR"] for cell_id in ("ACH-000001", "ACH-000003")]
        self.assertAlmostEqual(math.fsum(observed), 0.0, places=12)
        self.assertAlmostEqual(
            math.fsum(value**2 for value in observed) / len(observed), 1.0, places=12
        )

    def test_zero_variance_and_too_few_observations_yield_missing_z(self) -> None:
        values = {
            "EGFR": (1.0, 1.0, 1.0),
            "BRAF": (2.0, 2.5, 3.5),
            "RAF1": (0.5, 1.5, 2.5),
            "MAP2K1": (1.2, 1.4, 1.7),
            "MAPK1": (4.0, 4.5, 5.0),
            "MAPK3": (3.0, 3.2, 3.4),
            "DUSP6": (2.2, 2.4, 2.6),
        }
        scores = stage_n.compute_expression_zscores(
            _profiles(_IDS3), _expression_grid(values)
        )
        for cell_id in _IDS3:
            self.assertIsNone(scores[cell_id]["EGFR"])

    def test_optional_copy_number_and_missing_semantics(self) -> None:
        values = {
            "EGFR": (1.0, 2.0, 3.0),
            "BRAF": (2.0, 2.5, 3.5),
            "RAF1": (0.5, 1.5, 2.5),
            "MAP2K1": (1.2, 1.4, 1.7),
            "MAPK1": (4.0, 4.5, 5.0),
            "MAPK3": (3.0, 3.2, 3.4),
            "DUSP6": (2.2, 2.4, 2.6),
        }
        mutations = (
            stage_n.MutationRecord(
                cell_line="ACH-000001",
                gene="BRAF",
                protein_change="p.V600E",
                variant_classification="Missense_Mutation",
                declared_hotspot=True,
            ),
        )
        without_cn = stage_n.build_cell_line_features(
            _profiles(_IDS3), mutations, _expression_grid(values)
        )
        self.assertEqual(without_cn.copy_number_genes, ())
        self.assertFalse(without_cn.copy_number_available)
        self.assertTrue(all(all(value is None for value in f.copy_number.values()) for f in without_cn.features))
        with_cn = stage_n.build_cell_line_features(
            _profiles(_IDS3),
            mutations,
            _expression_grid(values),
            _copy_number_grid(0.5),
        )
        self.assertEqual(with_cn.copy_number_genes, stage_n.COPY_NUMBER_GENES)
        self.assertTrue(with_cn.copy_number_available)
        self.assertTrue(all(value == 0.5 for f in with_cn.features for value in f.copy_number.values()))

    def test_invalid_records_rejected(self) -> None:
        values = {
            "EGFR": (1.0, 2.0, 3.0),
            "BRAF": (2.0, 2.5, 3.5),
            "RAF1": (0.5, 1.5, 2.5),
            "MAP2K1": (1.2, 1.4, 1.7),
            "MAPK1": (4.0, 4.5, 5.0),
            "MAPK3": (3.0, 3.2, 3.4),
            "DUSP6": (2.2, 2.4, 2.6),
        }
        records = _expression_grid(values)
        unknown_cell = stage_n.MutationRecord(
            cell_line="ACH-999999",
            gene="BRAF",
            protein_change="p.V600E",
            variant_classification="Missense_Mutation",
            declared_hotspot=True,
        )
        with self.assertRaises(ContractError):
            stage_n.build_cell_line_features(_profiles(_IDS3), (unknown_cell,), records)
        duplicate = stage_n.ExpressionRecord("ACH-000001", "EGFR", 1.0)
        with self.assertRaises(ContractError):
            stage_n.build_cell_line_features(
                _profiles(_IDS3), (), (*records, duplicate)
            )
        with self.assertRaises(ContractError):
            stage_n.build_cell_line_features(_profiles(_IDS3), (), records[:-1])
        with self.assertRaises(ContractError):
            stage_n.build_cell_line_features((), (), records)
        with self.assertRaises(ContractError):
            stage_n.ExpressionRecord("ACH-000001", "TP53", 1.0)
        with self.assertRaises(ContractError):
            stage_n.CellLineProfile("not-an-ach", "name", "tissue", "lineage")

    def test_features_are_deterministic_and_digestible(self) -> None:
        values = {
            "EGFR": (1.0, 2.0, 3.0),
            "BRAF": (2.0, 2.5, 3.5),
            "RAF1": (0.5, 1.5, 2.5),
            "MAP2K1": (1.2, 1.4, 1.7),
            "MAPK1": (4.0, 4.5, 5.0),
            "MAPK3": (3.0, 3.2, 3.4),
            "DUSP6": (2.2, 2.4, 2.6),
        }
        first = stage_n.build_cell_line_features(_profiles(_IDS3), (), _expression_grid(values))
        second = stage_n.build_cell_line_features(_profiles(_IDS3), (), _expression_grid(values))
        self.assertEqual(first.content_digest, second.content_digest)
        self.assertEqual(first.features[0].digest, second.features[0].digest)
        with self.assertRaises(ContractError):
            first.requirement("ACH-999999")


class TestPathwayActivity(unittest.TestCase):
    def test_declared_formula(self) -> None:
        feature = _fixture_feature("ACH-000001")
        coefficients = stage_n.EXAMPLE_ACTIVITY_COEFFICIENTS
        activity = stage_n.pathway_activity(feature, coefficients)
        expected_log = coefficients.intercept
        for gene in stage_n.HOTSPOT_GENES:
            flag = 1.0 if feature.hotspot_call(gene) else 0.0
            expected_log += coefficients.mutation_effects[gene] * flag
        for gene in stage_n.EXPRESSION_GENES:
            expected_log += coefficients.expression_effects[gene] * feature.expression_z[gene]
        self.assertAlmostEqual(activity.log_activity, expected_log, places=12)
        self.assertAlmostEqual(activity.activity, math.exp(expected_log), places=10)
        self.assertAlmostEqual(
            math.fsum(item.contribution for item in activity.contributions),
            activity.log_activity,
            places=12,
        )
        self.assertEqual(activity.contributions[0].parameter, "b_intercept")
        self.assertEqual(len(activity.contributions), 1 + 3 + 7)
        self.assertEqual(activity.imputed_expression, ())

    def test_multi_hotspot_and_missing_expression_imputed(self) -> None:
        base = _fixture_feature("ACH-000005")
        self.assertEqual(base.hotspot_genes, frozenset({"KRAS", "NRAS"}))
        expression = dict(base.expression_z)
        expression["DUSP6"] = None
        modified = replace(base, expression_z=expression)
        activity = stage_n.pathway_activity(
            modified, stage_n.EXAMPLE_ACTIVITY_COEFFICIENTS
        )
        self.assertEqual(activity.imputed_expression, ("DUSP6",))
        dusp6_term = [
            item
            for item in activity.contributions
            if item.parameter == stage_n.EXPRESSION_COEFFICIENT_PARAMETERS["DUSP6"]
        ][0]
        self.assertEqual(dusp6_term.feature_value, 0.0)
        self.assertEqual(dusp6_term.contribution, 0.0)

    def test_hotspot_contribution_matches_coefficient(self) -> None:
        base = _fixture_feature("ACH-000008")  # no hotspot
        self.assertEqual(base.hotspot_genes, frozenset())
        with_hotspot = replace(
            base,
            hotspot_variants={"KRAS": ("p.G12D",)},
        )
        coefficients = stage_n.EXAMPLE_ACTIVITY_COEFFICIENTS
        without = stage_n.pathway_activity(base, coefficients)
        with_flag = stage_n.pathway_activity(with_hotspot, coefficients)
        self.assertAlmostEqual(
            with_flag.log_activity - without.log_activity,
            coefficients.mutation_effects["KRAS"],
            places=12,
        )

    def test_copy_number_does_not_enter_v1_link(self) -> None:
        feature = _fixture_feature("ACH-000002")
        modified_cn = replace(
            feature, copy_number={gene: 2.5 for gene in stage_n.COPY_NUMBER_GENES}
        )
        first = stage_n.pathway_activity(feature, stage_n.EXAMPLE_ACTIVITY_COEFFICIENTS)
        second = stage_n.pathway_activity(
            modified_cn, stage_n.EXAMPLE_ACTIVITY_COEFFICIENTS
        )
        self.assertEqual(first.log_activity, second.log_activity)

    def test_coefficient_validation(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_n.ActivityCoefficients(
                intercept=0.0,
                mutation_effects={"BRAF": 1.0, "KRAS": 1.0, "NRAS": 1.0},
                expression_effects={
                    "EGFR": 0.0,
                    "BRAF": 0.5,
                    "RAF1": 0.0,
                    "MAP2K1": 0.0,
                    "MAPK1": 0.0,
                    "MAPK3": 0.0,
                    "DUSP6": 0.0,
                },
            )
        self.assertIn("E-EVIDENCE-001", _codes(caught))
        with self.assertRaises(ContractError):
            stage_n.ActivityCoefficients(
                intercept=0.0,
                mutation_effects={"BRAF": 1.0, "KRAS": 1.0},
                expression_effects=dict(stage_n.EXAMPLE_ACTIVITY_COEFFICIENTS.expression_effects),
            )
        with self.assertRaises(ContractError):
            stage_n.ActivityCoefficients(
                intercept=float("nan"),
                mutation_effects=dict(stage_n.EXAMPLE_ACTIVITY_COEFFICIENTS.mutation_effects),
                expression_effects=dict(stage_n.EXAMPLE_ACTIVITY_COEFFICIENTS.expression_effects),
            )
        with self.assertRaises(ContractError):
            stage_n.pathway_activity(
                _fixture_feature("ACH-000001"), {"intercept": 0.0}  # type: ignore[arg-type]
            )

    def test_no_per_cell_free_parameters(self) -> None:
        self.assertNotIn("depmap_id", stage_n.ActivityCoefficients.__dataclass_fields__)
        self.assertEqual(
            tuple(
                name
                for name in stage_n.pathway_activity.__code__.co_varnames[
                    : stage_n.pathway_activity.__code__.co_argcount
                ]
            ),
            ("features", "coefficients"),
        )
        self.assertEqual(
            stage_n.pathway_activity(_fixture_feature("ACH-000001"), stage_n.EXAMPLE_ACTIVITY_COEFFICIENTS).depmap_id,
            "ACH-000001",
        )

    def test_auc_link_formula_and_stability(self) -> None:
        self.assertAlmostEqual(
            stage_n.auc_link(3.0, drug_offset=-0.5, log_potency=2.5), 0.5, places=12
        )
        self.assertAlmostEqual(
            stage_n.auc_link(
                3.0,
                drug_offset=-0.5,
                log_potency=1.5,
            ),
            0.7310585786300049,
            places=12,
        )
        low = stage_n.auc_link(-8.0, drug_offset=0.0, log_potency=0.0)
        high = stage_n.auc_link(8.0, drug_offset=0.0, log_potency=0.0)
        self.assertLess(low, high)
        self.assertTrue(math.isfinite(stage_n.auc_link(-1000.0, drug_offset=0.0, log_potency=0.0)))
        self.assertTrue(math.isfinite(stage_n.auc_link(1000.0, drug_offset=0.0, log_potency=0.0)))
        with self.assertRaises(ContractError):
            stage_n.auc_link(float("nan"), drug_offset=0.0, log_potency=0.0)


class TestOfflineAndScope(unittest.TestCase):
    def test_no_network_imports(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
        self.assertFalse(imports & FORBIDDEN_NETWORK_MODULES, imports)

    def test_no_fitting_or_black_box_api(self) -> None:
        names = {name for name in dir(stage_n) if not name.startswith("_")}
        for name in names:
            for prefix in FORBIDDEN_FIT_PREFIXES:
                self.assertFalse(name.startswith(prefix), name)

    def test_loading_uses_no_socket(self) -> None:
        def blocked(*args, **kwargs):
            raise AssertionError("Stage N-1 opened a network connection")

        with mock.patch("socket.socket", side_effect=blocked), mock.patch(
            "socket.create_connection", side_effect=blocked
        ), mock.patch("urllib.request.urlopen", side_effect=blocked):
            stage_n.load_feature_fixture()
            stage_n.load_fixture_snapshot()

    def test_forbidden_claim_categories_declared(self) -> None:
        self.assertTrue(stage_n.PATHWAY_MODULE.scope.steady_state_auc_link)
        self.assertIn("time_resolved_dynamics", stage_n.FORBIDDEN_CLAIMS)
        self.assertIn("black_box_prediction", stage_n.FORBIDDEN_CLAIMS)
        self.assertIn("absolute_concentration", stage_n.FORBIDDEN_CLAIMS)


if __name__ == "__main__":
    unittest.main()
