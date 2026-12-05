"""Stage F0 real transcriptome source, panel and binding contracts.

The fixture is a deterministic subset of real 10x Genomics PBMC 1k (v3) raw UMI
counts.  Tests verify source bytes, raw-count semantics, versioned entity
mapping, zero handling, adapter-level claim gates and the closed readiness
gates.  No test asserts absolute molecule numbers, rates or trajectories.
"""

import gzip
import hashlib
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

import cytoweave as cw
from cytoweave.transcriptome_examples import (
    CAPTURE_EFFICIENCY_PARAMETER,
    PBMC_PANEL_GENES,
    PBMC_PANEL_SYMBOLS,
    REAL_TRANSCRIPTOME_ALLOWED_CLAIMS,
    REAL_TRANSCRIPTOME_NONIDENTIFIABLE,
    declared_molecule_count_model,
    pbmc_entity_map,
    real_transcriptome_case,
    validate_real_transcriptome_declarations,
)
from cytoweave.transcriptome_source import (
    GeneEntityMapEntry,
    GeneEntityMapSpec,
    adapt_10x_snapshot,
    load_10x_snapshot,
    read_10x_matrix,
    write_panel_npz,
)


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "pbmc_1k_v3_subset"
MATRIX_FILES = ("matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz")


def independent_dense_panel(directory: Path, genes: tuple[str, ...], n_cells: int) -> np.ndarray:
    """Parse the fixture without the adapter, as a cross-check of the counts."""

    with gzip.open(directory / "features.tsv.gz", "rt", encoding="utf-8") as handle:
        features = [line.rstrip("\n").split("\t") for line in handle]
    index = {row[0]: position for position, row in enumerate(features)}
    with gzip.open(directory / "barcodes.tsv.gz", "rt", encoding="utf-8") as handle:
        barcodes = [line.rstrip("\n") for line in handle]
    rows = [index[gene] for gene in genes]
    lookup = {row: position for position, row in enumerate(rows)}
    dense = np.zeros((len(rows), n_cells), dtype=np.int64)
    with gzip.open(directory / "matrix.mtx.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) != 3:
                continue
            row, col, value = (int(item) for item in parts)
            if row - 1 in lookup and col - 1 < n_cells:
                dense[lookup[row - 1], col - 1] = value
    assert len(barcodes) >= n_cells
    return dense


class FixtureCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="transcriptome-", dir=ROOT / "working")
        self.workdir = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def copy_fixture(self) -> Path:
        target = self.workdir / "snapshot"
        shutil.copytree(FIXTURE, target)
        return target

    def assertContractCode(self, code, function, *args, **kwargs):
        with self.assertRaises(cw.ContractError) as caught:
            function(*args, **kwargs)
        self.assertIn(code, {item.code for item in caught.exception.report.errors})
        return caught.exception


class SnapshotTests(FixtureCase):
    def test_verified_snapshot_declares_provenance_and_dimensions(self):
        snapshot = load_10x_snapshot(FIXTURE)

        self.assertEqual(snapshot.snapshot_id, "10x-pbmc-1k-v3-subset")
        self.assertEqual(snapshot.license, "CC BY 4.0")
        self.assertEqual(snapshot.cellranger_version, "3.0.0")
        self.assertEqual(snapshot.assembly, "GRCh38")
        self.assertEqual(snapshot.dimensions, {"features": 8, "barcodes": 200, "nnz": 763})
        self.assertEqual(set(snapshot.file_digests), set(MATRIX_FILES))
        for name in MATRIX_FILES:
            self.assertEqual(
                snapshot.file_digests[name],
                hashlib.sha256((FIXTURE / name).read_bytes()).hexdigest(),
            )
        self.assertTrue(snapshot.subset_rule)
        self.assertTrue(snapshot.source_files)

    def test_expected_digests_are_enforced(self):
        expected = {
            name: hashlib.sha256((FIXTURE / name).read_bytes()).hexdigest()
            for name in MATRIX_FILES
        }
        self.assertEqual(load_10x_snapshot(FIXTURE, expected_digests=expected).snapshot_id, "10x-pbmc-1k-v3-subset")

        tampered = dict(expected)
        tampered["matrix.mtx.gz"] = "0" * 64
        self.assertContractCode("E-REF-001", load_10x_snapshot, FIXTURE, expected_digests=tampered)

    def test_missing_manifest_is_rejected(self):
        directory = self.copy_fixture()
        (directory / "snapshot.json").unlink()
        self.assertContractCode("E-REF-001", load_10x_snapshot, directory)

    def test_manifest_digest_mismatch_is_rejected(self):
        directory = self.copy_fixture()
        manifest = (directory / "snapshot.json").read_text(encoding="utf-8")
        (directory / "snapshot.json").write_text(
            manifest.replace("10x-pbmc-1k-v3-subset", "10x-pbmc-1k-v3-subset"), encoding="utf-8",
        )
        # Rewrite one recorded digest so manifest and bytes disagree.
        import json

        payload = json.loads(manifest)
        payload["subset_files"]["barcodes.tsv.gz"]["sha256"] = "1" * 64
        (directory / "snapshot.json").write_text(json.dumps(payload), encoding="utf-8")
        self.assertContractCode("E-REF-001", load_10x_snapshot, directory)

    def test_non_integer_matrix_header_is_rejected(self):
        directory = self.copy_fixture()
        text = gzip.decompress((directory / "matrix.mtx.gz").read_bytes()).decode("utf-8")
        text = text.replace("coordinate integer general", "coordinate real general", 1)
        (directory / "matrix.mtx.gz").write_bytes(gzip.compress(text.encode("utf-8")))
        import json

        payload = json.loads((directory / "snapshot.json").read_text(encoding="utf-8"))
        payload["subset_files"]["matrix.mtx.gz"]["sha256"] = hashlib.sha256(
            (directory / "matrix.mtx.gz").read_bytes()
        ).hexdigest()
        (directory / "snapshot.json").write_text(json.dumps(payload), encoding="utf-8")

        # The integer MatrixMarket header is part of snapshot verification.
        self.assertContractCode("E-OBS-001", load_10x_snapshot, directory)
    def test_unsupported_feature_modality_is_rejected(self):
        directory = self.copy_fixture()
        text = gzip.decompress((directory / "features.tsv.gz").read_bytes()).decode("utf-8")
        text = text.replace("Gene Expression", "Antibody Capture", 1)
        (directory / "features.tsv.gz").write_bytes(gzip.compress(text.encode("utf-8")))
        import json

        payload = json.loads((directory / "snapshot.json").read_text(encoding="utf-8"))
        payload["subset_files"]["features.tsv.gz"]["sha256"] = hashlib.sha256(
            (directory / "features.tsv.gz").read_bytes()
        ).hexdigest()
        (directory / "snapshot.json").write_text(json.dumps(payload), encoding="utf-8")

        snapshot = load_10x_snapshot(directory)
        self.assertContractCode("E-CAP-001", read_10x_matrix, directory, snapshot)

    def test_duplicated_barcode_is_rejected(self):
        directory = self.copy_fixture()
        with gzip.open(directory / "barcodes.tsv.gz", "rt", encoding="utf-8") as handle:
            barcodes = [line.rstrip("\n") for line in handle]
        barcodes[1] = barcodes[0]
        with gzip.open(directory / "barcodes.tsv.gz", "wt", encoding="utf-8") as handle:
            handle.write("\n".join(barcodes) + "\n")
        import json

        payload = json.loads((directory / "snapshot.json").read_text(encoding="utf-8"))
        payload["subset_files"]["barcodes.tsv.gz"]["sha256"] = hashlib.sha256(
            (directory / "barcodes.tsv.gz").read_bytes()
        ).hexdigest()
        (directory / "snapshot.json").write_text(json.dumps(payload), encoding="utf-8")

        snapshot = load_10x_snapshot(directory)
        self.assertContractCode("E-REF-001", read_10x_matrix, directory, snapshot)


class EntityMapTests(FixtureCase):
    def test_versioned_map_is_exact_and_unique(self):
        mapping = pbmc_entity_map()

        self.assertEqual(mapping.map_version, "10x-pbmc-1k-v3-ensembl-v1")
        self.assertEqual(len(mapping.entries), len(PBMC_PANEL_GENES))
        self.assertEqual(
            tuple(entry.ensembl_id for entry in mapping.entries), PBMC_PANEL_GENES,
        )
        self.assertEqual(tuple(entry.symbol for entry in mapping.entries), PBMC_PANEL_SYMBOLS)
        for entry in mapping.entries:
            self.assertEqual(entry.entity_id, entry.ensembl_id)
            self.assertEqual(entry.entity_type, "mRNA")

    def test_duplicate_gene_mapping_is_rejected(self):
        entry = GeneEntityMapEntry("ENSG00000167286", "CD3D", "ENSG00000167286")
        self.assertContractCode(
            "E-REF-001", GeneEntityMapSpec, "v1", (entry, entry.updated(symbol="CD3D_alt")),
        )

    def test_duplicate_entity_id_is_rejected(self):
        self.assertContractCode(
            "E-REF-001", GeneEntityMapSpec, "v1", (
                GeneEntityMapEntry("ENSG00000167286", "CD3D", "shared"),
                GeneEntityMapEntry("ENSG00000156738", "MS4A1", "shared"),
            ),
        )

    def test_empty_map_version_is_rejected(self):
        self.assertContractCode(
            "E-SCHEMA-001", GeneEntityMapSpec, "  ",
            (GeneEntityMapEntry("ENSG00000167286", "CD3D", "ENSG00000167286"),),
        )


class PanelTests(FixtureCase):
    def setUp(self):
        super().setUp()
        self.snapshot = load_10x_snapshot(FIXTURE)
        self.matrix = read_10x_matrix(FIXTURE, self.snapshot)

    def test_panel_reproduces_source_counts_without_transformation(self):
        panel = adapt_10x_snapshot(self.matrix, pbmc_entity_map(), PBMC_PANEL_GENES)
        expected = independent_dense_panel(FIXTURE, PBMC_PANEL_GENES, len(self.matrix.barcodes))

        self.assertEqual(panel.shape, (8, 200))
        np.testing.assert_array_equal(panel.values, expected)
        self.assertEqual(panel.state_refs, PBMC_PANEL_GENES)
        self.assertEqual(panel.symbols, PBMC_PANEL_SYMBOLS)
        self.assertEqual(panel.barcodes, self.matrix.barcodes)
        self.assertEqual(panel.cell_selection_rule, "all barcodes in snapshot order")
        self.assertTrue(np.all(panel.values >= 0))

    def test_panel_selection_and_digest_are_deterministic(self):
        first = adapt_10x_snapshot(self.matrix, pbmc_entity_map(), PBMC_PANEL_GENES)
        second = adapt_10x_snapshot(self.matrix, pbmc_entity_map(), PBMC_PANEL_GENES)
        self.assertEqual(first.panel_digest, second.panel_digest)

        subset = adapt_10x_snapshot(
            self.matrix, pbmc_entity_map(), PBMC_PANEL_GENES[:2],
            cell_selection=self.matrix.barcodes[:10],
        )
        self.assertEqual(subset.shape, (2, 10))
        self.assertEqual(subset.cell_selection_rule, "explicitly declared barcode selection")
        self.assertNotEqual(subset.panel_digest, first.panel_digest)

    def test_unmapped_panel_gene_is_rejected(self):
        partial = GeneEntityMapSpec(
            "partial-v1",
            tuple(
                GeneEntityMapEntry(gene, symbol, gene)
                for gene, symbol in zip(PBMC_PANEL_GENES[:-1], PBMC_PANEL_SYMBOLS[:-1])
            ),
        )
        self.assertContractCode(
            "E-REF-001", adapt_10x_snapshot, self.matrix, partial, PBMC_PANEL_GENES,
        )

    def test_symbol_disagreement_with_snapshot_is_rejected(self):
        wrong = GeneEntityMapSpec(
            "wrong-symbol-v1",
            tuple(
                GeneEntityMapEntry(gene, "WRONG" if index == 0 else symbol, gene)
                for index, (gene, symbol) in enumerate(zip(PBMC_PANEL_GENES, PBMC_PANEL_SYMBOLS))
            ),
        )
        self.assertContractCode(
            "E-REF-001", adapt_10x_snapshot, self.matrix, wrong, PBMC_PANEL_GENES,
        )

    def test_unknown_gene_and_unknown_barcode_are_rejected(self):
        self.assertContractCode(
            "E-REF-001", adapt_10x_snapshot, self.matrix, pbmc_entity_map(), ("ENSG99999999999",),
        )
        self.assertContractCode(
            "E-REF-001", adapt_10x_snapshot, self.matrix, pbmc_entity_map(), PBMC_PANEL_GENES,
            cell_selection=("NOT-A-BARCODE",),
        )

    def test_written_panel_is_a_raw_count_npz_with_all_false_mask(self):
        panel = adapt_10x_snapshot(self.matrix, pbmc_entity_map(), PBMC_PANEL_GENES)
        path = self.workdir / "panel.npz"
        reference = write_panel_npz(panel, path)

        self.assertEqual(reference["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(reference["media_type"], "application/x-npz")
        with np.load(path, allow_pickle=False) as archive:
            self.assertEqual(tuple(archive["axes"].tolist()), ("state_ref", "cell", "gene"))
            self.assertFalse(np.any(archive["missing_mask"]))
            self.assertEqual(str(archive["semantics"].item()), "UMI_count")
            self.assertEqual(str(archive["unit"].item()), "molecule")
            self.assertEqual(archive["values"].dtype, np.int64)
            np.testing.assert_array_equal(archive["values"][:, :, 0], panel.values)


class DeclarationGateTests(FixtureCase):
    def test_allowed_declaration_passes(self):
        validate_real_transcriptome_declarations(
            intended_claims=REAL_TRANSCRIPTOME_ALLOWED_CLAIMS,
            nonidentifiable_claims=REAL_TRANSCRIPTOME_NONIDENTIFIABLE,
            identifiable_parameter_refs=(),
            time={"kind": "untimed", "values_ref": None},
            design={"batch_key": "library_batch", "context_key": "donor_context"},
        )

    def test_only_distribution_level_claims_are_allowed(self):
        self.assertContractCode(
            "E-CLAIM-001", validate_real_transcriptome_declarations,
            intended_claims=("distribution_fit", "unique_dynamics"),
            nonidentifiable_claims=REAL_TRANSCRIPTOME_NONIDENTIFIABLE,
        )

    def test_mandatory_nonidentifiable_claims_cannot_be_dropped(self):
        self.assertContractCode(
            "E-CLAIM-001", validate_real_transcriptome_declarations,
            intended_claims=("distribution_fit",),
            nonidentifiable_claims=("unique_dynamics",),
        )

    def test_capture_efficiency_cannot_be_declared_identified(self):
        self.assertContractCode(
            "E-CLAIM-001", validate_real_transcriptome_declarations,
            intended_claims=("distribution_fit",),
            nonidentifiable_claims=REAL_TRANSCRIPTOME_NONIDENTIFIABLE,
            identifiable_parameter_refs=(CAPTURE_EFFICIENCY_PARAMETER,),
        )

    def test_time_role_must_stay_a_single_untimed_slice(self):
        self.assertContractCode(
            "E-TIME-001", validate_real_transcriptome_declarations,
            intended_claims=("distribution_fit",),
            nonidentifiable_claims=REAL_TRANSCRIPTOME_NONIDENTIFIABLE,
            time={"kind": "untimed", "values_ref": "cell"},
        )

    def test_batch_and_context_keys_must_differ(self):
        self.assertContractCode(
            "E-SCHEMA-001", validate_real_transcriptome_declarations,
            intended_claims=("distribution_fit",),
            nonidentifiable_claims=REAL_TRANSCRIPTOME_NONIDENTIFIABLE,
            design={"batch_key": "same", "context_key": "same"},
        )


class RealBindingTests(FixtureCase):
    def test_real_panel_binds_with_closed_gates_and_observed_zeros(self):
        example = real_transcriptome_case(FIXTURE, self.workdir)

        self.assertEqual(example.dataset.axes, ("state_ref", "cell", "gene"))
        self.assertEqual(example.dataset.shape, (8, 200, 1))
        self.assertEqual(example.dataset.semantics, "UMI_count")
        self.assertEqual(example.dataset.coordinates["state_ref"], PBMC_PANEL_GENES)
        self.assertEqual(example.dataset.coordinates["gene"], ("pbmc_1k_v3_gene_panel",))
        self.assertEqual(example.dataset.n_missing, 0)
        self.assertFalse(np.any(example.dataset.missing_mask))
        self.assertGreater(example.dataset.descriptive_statistics["zero_proportion"], 0.0)
        self.assertEqual(
            example.dataset.descriptive_statistics["evidence_scope"],
            "descriptive_only_not_dynamics_validation",
        )

        readiness = example.readiness
        self.assertTrue(readiness["observation_binding_ready"])
        self.assertFalse(readiness["simulation_ready"])
        self.assertFalse(readiness["fit_ready"])
        self.assertFalse(readiness["identify_ready"])
        self.assertEqual(readiness["time_kind"], "untimed")
        self.assertEqual(readiness["n_time_slices"], 1)

    def test_binding_declares_molecule_count_states_and_thinning(self):
        example = real_transcriptome_case(FIXTURE, self.workdir)
        spec = example.binding.observation_spec

        self.assertEqual(spec.modality, "scrna_seq")
        self.assertEqual(spec.observation_operator["operator_type"], "thinning")
        self.assertEqual(spec.observation_operator["parameters"]["capture_efficiency"], "q")
        self.assertEqual(spec.state["dynamic_layers"], ("CME",))
        for variable in spec.state["variables"]:
            self.assertEqual(variable["semantics"], "molecule_count")
            self.assertEqual(variable["support"], "nonnegative_integer")
        self.assertIn("capture_efficiency", spec.identifiability["nonidentifiable_claims"])
        self.assertEqual(spec.identifiability["identifiable_parameter_refs"], ())
        self.assertEqual(spec.intended_claims, ("distribution_fit",))

    def test_declared_model_has_integer_states_and_no_bound_kinetics(self):
        model = declared_molecule_count_model(PBMC_PANEL_GENES, PBMC_PANEL_SYMBOLS)

        self.assertTrue(cw.validate_model(model).ok)
        self.assertEqual(model.state_order, PBMC_PANEL_GENES)
        for variable in model.variables:
            self.assertEqual(variable.unit, "molecule")
            self.assertEqual(variable.domain, "nonnegative_integer")
        self.assertEqual([item.id for item in model.parameters], ["q"])
        for channel in model.channels:
            self.assertEqual(channel.rate_dag, {"type": "registered", "version": "1"})

    def test_case_rejects_overreaching_claims(self):
        self.assertContractCode(
            "E-CLAIM-001", real_transcriptome_case, FIXTURE, self.workdir,
            intended_claims=("absolute_molecule_number",),
        )

    def test_case_replays_deterministically(self):
        first = real_transcriptome_case(FIXTURE, self.workdir / "a")
        second = real_transcriptome_case(FIXTURE, self.workdir / "b")

        self.assertEqual(first.panel.panel_digest, second.panel.panel_digest)
        self.assertEqual(first.snapshot.snapshot_digest, second.snapshot.snapshot_digest)
        np.testing.assert_array_equal(first.dataset.values, second.dataset.values)
        self.assertEqual(
            first.dataset.descriptive_statistics, second.dataset.descriptive_statistics,
        )


if __name__ == "__main__":
    unittest.main()
