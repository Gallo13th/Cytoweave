"""Stage F1 real proteomics and metabolomics intensity contracts.

The fixtures are deterministic subsets of real public data: PRIDE PXD006847
MaxQuant LFQ protein intensities and PLOS Biology LC-MS metabolite peak areas.
Tests verify source bytes, verbatim value handling, declared censoring, versioned
analyte mapping, adapter-level claim gates, the registered lognormal response
kernel and the closed readiness gates.  No test asserts absolute concentration,
protein activity, flux or any rate.
"""

import dataclasses
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from scipy.special import log_ndtr

import cytoweave as cw
from cytoweave.intensity_data import load_intensity_data
from cytoweave.intensity_examples import (
    DECLARED_RESPONSE_SCALE,
    DECLARED_SIGMA,
    INTENSITY_ALLOWED_CLAIMS,
    METABOLOME_NONIDENTIFIABLE,
    PROTEOME_NONIDENTIFIABLE,
    declared_concentration_model,
    real_metabolome_case,
    real_metabolome_time_case,
    real_proteome_case,
    validate_intensity_declarations,
)
from cytoweave.intensity_source import (
    AnalyteEntityMapEntry,
    AnalyteEntityMapSpec,
    adapt_intensity_table,
    load_intensity_table_snapshot,
    read_intensity_table,
    write_intensity_npz,
)
from cytoweave.observation import lognormal_intensity_kernel, log_prob, observe_intensity


ROOT = Path(__file__).resolve().parents[1]
PROTEOME = ROOT / "tests" / "fixtures" / "pxd006847_proteome_subset"
METABOLOME = ROOT / "tests" / "fixtures" / "plos_biology_metabolome_subset"
TIME_METABOLOME = ROOT / "tests" / "fixtures" / "plos_biology_metabolome_time_subset"


def independent_tsv_values(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    """Read the fixture table without the adapter, as a cross-check."""

    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    sample_ids = header[2:]
    analyte_ids: list[str] = []
    values = []
    for line in lines[1:]:
        parts = line.split("\t")
        analyte_ids.append(parts[0])
        values.append([float(item) for item in parts[2:]])
    return analyte_ids, sample_ids, np.asarray(values, dtype=float)


class IntensityCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="intensity-", dir=ROOT / "working")
        self.workdir = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def assertContractCode(self, code, function, *args, **kwargs):
        with self.assertRaises(cw.ContractError) as caught:
            function(*args, **kwargs)
        self.assertIn(code, {item.code for item in caught.exception.report.errors})
        return caught.exception


class KernelTests(IntensityCase):
    def test_kernel_declares_response_noise_and_censoring(self):
        kernel = lognormal_intensity_kernel(
            "prot", ("P1",), 1000.0, 0.3,
            observed_axes=("sample",), observed_unit="1", response_unit="1/mM", detection_limit=50.0,
        )

        self.assertEqual(kernel.operator_ref["operator"], "lognormal_intensity_response")
        self.assertEqual(kernel.operator_ref["response_scale"], 1000.0)
        self.assertEqual(kernel.operator_ref["sigma"], 0.3)
        self.assertEqual(kernel.operator_ref["detection_limit"], 50.0)
        self.assertEqual(kernel.likelihood_ref["family"], "lognormal")
        self.assertEqual(kernel.support, "positive_real")
        self.assertEqual(
            kernel.design_requirements["censoring_policy"], "left_censored_below_detection_limit",
        )

    def test_kernel_rejects_invalid_response_and_noise(self):
        self.assertContractCode(
            "E-NUM-001", lognormal_intensity_kernel, "k", ("P1",), 0.0, 0.3,
        )
        self.assertContractCode(
            "E-NUM-001", lognormal_intensity_kernel, "k", ("P1",), 1000.0, -0.1,
        )
        self.assertContractCode(
            "E-NUM-001", lognormal_intensity_kernel, "k", ("P1",), True, 0.3,
        )
        self.assertContractCode(
            "E-REF-001", lognormal_intensity_kernel, "k", ("P1",), 1000.0, 0.3,
            detection_limit={"parameter_ref": "lod"},
        )

    def test_kernel_rejects_unknown_state_domain(self):
        self.assertContractCode(
            "E-OBS-001", lognormal_intensity_kernel, "k", ("P1",), 1000.0, 0.3,
            state_domains={"P1": "categorical"},
        )

    def test_sampling_is_positive_deterministic_and_censors_below_limit(self):
        kernel = lognormal_intensity_kernel(
            "prot", ("P1", "P2"), 1000.0, 0.3,
            observed_axes=("sample",), observed_unit="1", response_unit="1/mM", detection_limit=50.0,
        )
        simulation = {
            "states": {"P1": np.asarray([1.0, 2.0]), "P2": np.asarray([0.5, 0.02])},
            "axes": ("sample",),
            "coordinates": {"sample": ("s1", "s2")},
            "units": {"P1": "mM", "P2": "mM"},
        }
        first = observe_intensity(kernel, simulation, None, 20261204)
        second = observe_intensity(kernel, simulation, None, 20261204)

        np.testing.assert_array_equal(first.values, second.values)
        self.assertEqual(first.values.dtype, np.float64)
        self.assertTrue(np.all(first.values > 0.0))
        self.assertEqual(first.missing_reasons, ("below_detection_limit",))
        self.assertTrue(bool(first.missing_mask[1, 1]))
        self.assertEqual(first.values[1, 1], 50.0)

    def test_sampling_requires_a_positive_latent_response(self):
        kernel = lognormal_intensity_kernel(
            "prot", ("P1",), 1000.0, 0.3, observed_axes=("sample",), response_unit="1/mM",
        )
        simulation = {
            "states": {"P1": np.asarray([0.0])},
            "axes": ("sample",),
            "coordinates": {"sample": ("s1",)},
            "units": {"P1": "mM"},
        }
        self.assertContractCode("E-OBS-001", observe_intensity, kernel, simulation, None, 7)

    def test_sampling_rejects_incompatible_response_units(self):
        kernel = lognormal_intensity_kernel(
            "prot", ("P1",), 1000.0, 0.3, observed_axes=("sample",), observed_unit="1", response_unit="1",
        )
        simulation = {
            "states": {"P1": np.asarray([1.0])},
            "axes": ("sample",),
            "coordinates": {"sample": ("s1",)},
            "units": {"P1": "mM"},
        }
        self.assertContractCode("E-UNIT-001", observe_intensity, kernel, simulation, None, 7)


class LogProbTests(IntensityCase):
    def setUp(self):
        super().setUp()
        self.kernel = lognormal_intensity_kernel(
            "prot", ("P1", "P2"), 1000.0, 0.3,
            observed_axes=("sample",), observed_unit="1", response_unit="1/mM", detection_limit=50.0,
        )
        self.simulation = {
            "states": {"P1": np.asarray([1.0, 2.0]), "P2": np.asarray([0.5, 0.02])},
            "axes": ("sample",),
            "coordinates": {"sample": ("s1", "s2")},
            "units": {"P1": "mM", "P2": "mM"},
        }

    def test_density_matches_the_declared_lognormal_form(self):
        observed = {
            "values": np.asarray([[900.0, 2100.0], [400.0, 600.0]]),
            "axes": ("state_ref", "sample"),
            "unit": "1",
            "missing_mask": np.zeros((2, 2), dtype=bool),
        }
        result = log_prob(self.kernel, observed, self.simulation)

        medians = np.asarray([[1000.0, 2000.0], [500.0, 20.0]])
        values = observed["values"]
        sigma = 0.3
        expected = (
            -np.log(values) - np.log(sigma) - 0.5 * np.log(2.0 * np.pi)
            - (np.log(values) - np.log(medians)) ** 2 / (2.0 * sigma ** 2)
        )
        self.assertEqual(result.n_valid, 4)
        np.testing.assert_allclose(result.values, expected.ravel(), rtol=0, atol=1e-12)
        self.assertAlmostEqual(result.total, float(expected.sum()), places=10)

    def test_censored_contribution_uses_the_declared_detection_limit(self):
        observed = {
            "values": np.asarray([[900.0, 2100.0], [400.0, 50.0]]),
            "axes": ("state_ref", "sample"),
            "unit": "1",
            "missing_mask": np.asarray([[False, False], [False, True]]),
            "missing_reasons": ("below_detection_limit",),
        }
        result = log_prob(self.kernel, observed, self.simulation)

        expected_censored = log_ndtr((np.log(50.0) - np.log(20.0)) / 0.3)
        self.assertEqual(result.n_valid, 4)
        self.assertAlmostEqual(float(result.values[-1]), float(expected_censored), places=12)

    def test_masked_elements_without_a_reason_are_rejected(self):
        observed = {
            "values": np.asarray([[900.0, 2100.0], [400.0, 50.0]]),
            "axes": ("state_ref", "sample"),
            "unit": "1",
            "missing_mask": np.asarray([[False, False], [False, True]]),
        }
        self.assertContractCode("E-OBS-001", log_prob, self.kernel, observed, self.simulation)

    def test_mixed_reasons_keep_every_censored_contribution(self):
        observed = {
            "values": np.asarray([[900.0, 2100.0], [np.nan, 50.0]]),
            "axes": ("state_ref", "sample"),
            "unit": "1",
            "missing_mask": np.asarray([[False, False], [True, True]]),
            "missing_reason": np.asarray([["", ""], ["not_reported", "below_detection_limit"]]),
        }
        result = log_prob(self.kernel, observed, self.simulation)

        medians = np.asarray([[1000.0, 2000.0], [500.0, 20.0]])
        sigma = 0.3
        observed_values = np.asarray([900.0, 2100.0])
        observed_medians = np.asarray([medians[0, 0], medians[0, 1]])
        observed_terms = (
            -np.log(observed_values)
            - np.log(sigma) - 0.5 * np.log(2.0 * np.pi)
            - (np.log(observed_values) - np.log(observed_medians)) ** 2 / (2.0 * sigma ** 2)
        )
        expected_censored = log_ndtr((np.log(50.0) - np.log(medians[1, 1])) / sigma)
        # two observed elements, one ordinary missing element excluded, one censored element included
        self.assertEqual(result.n_valid, 3)
        self.assertAlmostEqual(result.total, float(observed_terms.sum() + expected_censored), places=10)
        self.assertAlmostEqual(float(result.values[-1]), float(expected_censored), places=12)

    def test_censored_placeholder_must_be_nan_or_the_declared_limit(self):
        observed = {
            "values": np.asarray([[900.0, 2100.0], [400.0, 25.0]]),
            "axes": ("state_ref", "sample"),
            "unit": "1",
            "missing_mask": np.asarray([[False, False], [False, True]]),
            "missing_reason": np.asarray([["", ""], ["", "below_detection_limit"]]),
        }
        self.assertContractCode("E-OBS-001", log_prob, self.kernel, observed, self.simulation)

    def test_censoring_without_a_declared_limit_is_rejected(self):
        kernel = lognormal_intensity_kernel(
            "prot", ("P1", "P2"), 1000.0, 0.3,
            observed_axes=("sample",), observed_unit="1", response_unit="1/mM",
        )
        observed = {
            "values": np.asarray([[900.0, 2100.0], [400.0, 50.0]]),
            "axes": ("state_ref", "sample"),
            "unit": "1",
            "missing_mask": np.asarray([[False, False], [False, True]]),
            "missing_reason": np.asarray([["", ""], ["", "below_detection_limit"]]),
        }
        self.assertContractCode("E-REF-001", log_prob, kernel, observed, self.simulation)

    def test_observed_intensity_equal_to_the_limit_is_accepted(self):
        observed = {
            "values": np.asarray([[900.0, 2100.0], [400.0, 50.0]]),
            "axes": ("state_ref", "sample"),
            "unit": "1",
            "missing_mask": np.zeros((2, 2), dtype=bool),
        }
        result = log_prob(self.kernel, observed, self.simulation)
        self.assertEqual(result.n_valid, 4)

    def test_non_positive_and_non_finite_observations_are_rejected(self):
        for values in (np.asarray([[900.0, 0.0], [400.0, 600.0]]), np.asarray([[900.0, np.nan], [400.0, 600.0]])):
            observed = {
                "values": values,
                "axes": ("state_ref", "sample"),
                "unit": "1",
                "missing_mask": np.zeros((2, 2), dtype=bool),
            }
            self.assertContractCode("E-OBS-001", log_prob, self.kernel, observed, self.simulation)


class SnapshotTests(IntensityCase):
    def test_proteome_snapshot_declares_provenance_and_detection_limit(self):
        snapshot = load_intensity_table_snapshot(PROTEOME)

        self.assertEqual(snapshot.snapshot_id, "pride-pxd006847-proteome-subset")
        self.assertEqual(snapshot.license, "EBI Terms of Use")
        self.assertEqual(snapshot.dimensions, {"analytes": 8, "samples": 9})
        self.assertEqual(snapshot.declared_detection_limit, 29783.0)
        self.assertIn("MNAR", snapshot.missing_mechanism)
        self.assertTrue(snapshot.calibration_refs)
        self.assertEqual(len(snapshot.panel), 8)
        self.assertEqual(
            snapshot.file_digests["intensities.tsv"],
            hashlib.sha256((PROTEOME / "intensities.tsv").read_bytes()).hexdigest(),
        )

    def test_metabolome_snapshot_declares_relative_intensity_without_limit(self):
        snapshot = load_intensity_table_snapshot(METABOLOME)

        self.assertEqual(snapshot.license, "CC BY 4.0")
        self.assertIsNone(snapshot.declared_detection_limit)
        self.assertEqual(snapshot.dimensions, {"analytes": 8, "samples": 6})

    def test_expected_digest_and_manifest_are_enforced(self):
        expected = {"intensities.tsv": hashlib.sha256((PROTEOME / "intensities.tsv").read_bytes()).hexdigest()}
        self.assertEqual(
            load_intensity_table_snapshot(PROTEOME, expected_digests=expected).snapshot_id,
            "pride-pxd006847-proteome-subset",
        )
        self.assertContractCode(
            "E-REF-001", load_intensity_table_snapshot, PROTEOME,
            expected_digests={"intensities.tsv": "0" * 64},
        )

        directory = self.workdir / "copy"
        shutil.copytree(PROTEOME, directory)
        (directory / "snapshot.json").unlink()
        self.assertContractCode("E-REF-001", load_intensity_table_snapshot, directory)

    def test_detection_limit_may_not_claim_model_identification(self):
        directory = self.workdir / "identified"
        shutil.copytree(PROTEOME, directory)
        payload = json.loads((directory / "snapshot.json").read_text(encoding="utf-8"))
        payload["detection_limit"]["identified_from_model"] = True
        (directory / "snapshot.json").write_text(json.dumps(payload), encoding="utf-8")
        self.assertContractCode("E-CLAIM-001", load_intensity_table_snapshot, directory)

    def test_below_limit_tokens_require_a_declared_detection_limit(self):
        snapshot = load_intensity_table_snapshot(METABOLOME)
        self.assertContractCode(
            "E-REF-001", read_intensity_table, METABOLOME, snapshot,
            below_limit_tokens=("0", "0.0"),
        )


class TableAndPanelTests(IntensityCase):
    def test_table_keeps_source_values_and_declares_censoring(self):
        snapshot = load_intensity_table_snapshot(PROTEOME)
        table = read_intensity_table(PROTEOME, snapshot)
        analyte_ids, sample_ids, expected = independent_tsv_values(PROTEOME / "intensities.tsv")

        self.assertEqual(list(table.analyte_ids), analyte_ids)
        self.assertEqual(list(table.sample_ids), sample_ids)
        self.assertEqual(table.shape, (8, 9))
        observed = ~table.missing_mask
        np.testing.assert_allclose(table.values[observed], expected[observed])
        self.assertEqual(int(np.count_nonzero(table.missing_mask)), 18)
        self.assertEqual(set(table.reasons[table.missing_mask].tolist()), {"below_detection_limit"})
        self.assertTrue(np.all(table.values[table.missing_mask] <= snapshot.declared_detection_limit))

    def test_metabolome_table_has_no_missing_values(self):
        snapshot = load_intensity_table_snapshot(METABOLOME)
        table = read_intensity_table(METABOLOME, snapshot)
        self.assertFalse(np.any(table.missing_mask))
        self.assertTrue(np.all(table.values > 0.0))

    def test_panel_reproduces_source_values_and_is_deterministic(self):
        snapshot = load_intensity_table_snapshot(PROTEOME)
        table = read_intensity_table(PROTEOME, snapshot)
        mapping = AnalyteEntityMapSpec(
            "test-map-v1",
            tuple(
                AnalyteEntityMapEntry(
                    analyte_id=item["analyte_id"],
                    analyte_name=item["analyte_name"],
                    entity_id=item["analyte_id"],
                    entity_type="protein",
                    group_members=tuple(item["protein_group_members"]),
                    gene_refs=tuple(item["gene_names"]),
                )
                for item in snapshot.panel
            ),
            gene_mapping_version="test-gene-map-v1",
        )
        panel = adapt_intensity_table(
            table, mapping, table.analyte_ids, panel_id="p", semantics="protein_intensity",
        )
        again = adapt_intensity_table(
            table, mapping, table.analyte_ids, panel_id="p", semantics="protein_intensity",
        )
        _, _, expected = independent_tsv_values(PROTEOME / "intensities.tsv")

        self.assertEqual(panel.panel_digest, again.panel_digest)
        observed = ~panel.missing_mask
        np.testing.assert_allclose(panel.values[observed], expected[observed])
        self.assertEqual(panel.detection_limit, 29783.0)

    def test_protein_group_members_must_match_the_source(self):
        snapshot = load_intensity_table_snapshot(PROTEOME)
        table = read_intensity_table(PROTEOME, snapshot)
        entry = AnalyteEntityMapEntry(
            analyte_id="P00338;Q6ZMR3;P07864", analyte_name="LDHA",
            entity_id="LDHA", entity_type="protein", group_members=("P00338",),
        )
        mapping = AnalyteEntityMapSpec("v1", (entry,), gene_mapping_version="g1")
        self.assertContractCode(
            "E-REF-001", adapt_intensity_table, table, mapping, ("P00338;Q6ZMR3;P07864",),
            semantics="protein_intensity",
        )

    def test_entity_map_requires_gene_mapping_version_for_proteins(self):
        entry = AnalyteEntityMapEntry(
            analyte_id="P1", analyte_name="P1", entity_id="P1", entity_type="protein",
            group_members=("P1",),
        )
        self.assertContractCode("E-REF-001", AnalyteEntityMapSpec, "v1", (entry,))

    def test_entity_map_rejects_duplicates_and_unknown_types(self):
        entry = AnalyteEntityMapEntry("M1", "M1", "M1", "metabolite")
        self.assertContractCode("E-REF-001", AnalyteEntityMapSpec, "v1", (entry, entry.updated(entity_id="M1b")))
        self.assertContractCode(
            "E-SCHEMA-001", AnalyteEntityMapSpec, "v1",
            (AnalyteEntityMapEntry("M1", "M1", "M1", "lipid"),),
        )

    def test_semantics_and_entity_type_must_agree(self):
        snapshot = load_intensity_table_snapshot(METABOLOME)
        table = read_intensity_table(METABOLOME, snapshot)
        mapping = AnalyteEntityMapSpec(
            "v1",
            tuple(
                AnalyteEntityMapEntry(item["analyte_id"], item["analyte_name"], item["analyte_id"], "metabolite")
                for item in snapshot.panel
            ),
        )
        self.assertContractCode(
            "E-REF-001", adapt_intensity_table, table, mapping, table.analyte_ids,
            semantics="protein_intensity",
        )

    def test_unknown_analyte_and_sample_are_rejected(self):
        snapshot = load_intensity_table_snapshot(METABOLOME)
        table = read_intensity_table(METABOLOME, snapshot)
        mapping = AnalyteEntityMapSpec(
            "v1",
            tuple(
                AnalyteEntityMapEntry(item["analyte_id"], item["analyte_name"], item["analyte_id"], "metabolite")
                for item in snapshot.panel
            ),
        )
        self.assertContractCode(
            "E-REF-001", adapt_intensity_table, table, mapping, ("NOT-AN-ANALYTE",),
            semantics="metabolite_relative_intensity",
        )
        self.assertContractCode(
            "E-REF-001", adapt_intensity_table, table, mapping, table.analyte_ids,
            sample_selection=("NOT-A-SAMPLE",), semantics="metabolite_relative_intensity",
        )

    def test_written_npz_preserves_mask_reasons_and_semantics(self):
        snapshot = load_intensity_table_snapshot(PROTEOME)
        table = read_intensity_table(PROTEOME, snapshot)
        mapping = AnalyteEntityMapSpec(
            "v1",
            tuple(
                AnalyteEntityMapEntry(
                    item["analyte_id"], item["analyte_name"], item["analyte_id"], "protein",
                    group_members=tuple(item["protein_group_members"]),
                )
                for item in snapshot.panel
            ),
            gene_mapping_version="g1",
        )
        panel = adapt_intensity_table(
            table, mapping, table.analyte_ids, panel_id="p", semantics="protein_intensity",
        )
        path = self.workdir / "panel.npz"
        reference = write_intensity_npz(panel, path)

        self.assertEqual(reference["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        with np.load(path, allow_pickle=False) as archive:
            self.assertEqual(tuple(archive["axes"].tolist()), ("state_ref", "sample", "analyte"))
            self.assertEqual(str(archive["semantics"].item()), "protein_intensity")
            self.assertEqual(archive["values"].dtype, np.float64)
            np.testing.assert_array_equal(archive["missing_mask"][:, :, 0], panel.missing_mask)
            self.assertEqual(
                set(archive["missing_reason"][archive["missing_mask"]].tolist()),
                {"below_detection_limit"},
            )


class DeclarationGateTests(IntensityCase):
    def test_allowed_declaration_passes(self):
        validate_intensity_declarations(
            intended_claims=INTENSITY_ALLOWED_CLAIMS,
            nonidentifiable_claims=PROTEOME_NONIDENTIFIABLE,
            mandatory_nonidentifiable=PROTEOME_NONIDENTIFIABLE,
            identifiable_parameter_refs=(),
            time={"kind": "untimed", "values_ref": None},
            design={"batch_key": "processing_batch", "context_key": "biological_context"},
        )

    def test_absolute_concentration_and_flux_claims_are_rejected(self):
        for claim in ("absolute_concentration", "reaction_flux", "protein_activity"):
            self.assertContractCode(
                "E-CLAIM-001", validate_intensity_declarations,
                intended_claims=("distribution_fit", claim),
                nonidentifiable_claims=PROTEOME_NONIDENTIFIABLE,
                mandatory_nonidentifiable=PROTEOME_NONIDENTIFIABLE,
            )

    def test_mandatory_nonidentifiable_claims_cannot_be_dropped(self):
        self.assertContractCode(
            "E-CLAIM-001", validate_intensity_declarations,
            intended_claims=INTENSITY_ALLOWED_CLAIMS,
            nonidentifiable_claims=INTENSITY_ALLOWED_CLAIMS,
            mandatory_nonidentifiable=METABOLOME_NONIDENTIFIABLE,
        )

    def test_response_parameters_cannot_be_declared_identified(self):
        self.assertContractCode(
            "E-CLAIM-001", validate_intensity_declarations,
            intended_claims=INTENSITY_ALLOWED_CLAIMS,
            nonidentifiable_claims=PROTEOME_NONIDENTIFIABLE,
            mandatory_nonidentifiable=PROTEOME_NONIDENTIFIABLE,
            identifiable_parameter_refs=("response_scale",),
        )

    def test_time_and_design_policies_are_enforced(self):
        self.assertContractCode(
            "E-TIME-001", validate_intensity_declarations,
            intended_claims=INTENSITY_ALLOWED_CLAIMS,
            nonidentifiable_claims=PROTEOME_NONIDENTIFIABLE,
            mandatory_nonidentifiable=PROTEOME_NONIDENTIFIABLE,
            time={"kind": "untimed", "values_ref": "sample"},
        )
        self.assertContractCode(
            "E-SCHEMA-001", validate_intensity_declarations,
            intended_claims=INTENSITY_ALLOWED_CLAIMS,
            nonidentifiable_claims=PROTEOME_NONIDENTIFIABLE,
            mandatory_nonidentifiable=PROTEOME_NONIDENTIFIABLE,
            design={"batch_key": "same", "context_key": "same"},
        )


class IntensityUnitAndCachedLikelihoodTests(IntensityCase):
    def test_equivalent_observation_parameter_units_preserve_sampling_and_log_prob(self):
        kernel = lognormal_intensity_kernel(
            "prot", ("P1",), {"parameter_ref": "response"}, {"parameter_ref": "sigma"},
            observed_axes=("sample",), observed_unit="1", response_unit="1/mM",
        )
        simulation = {
            "states": {"P1": np.asarray([1.0, 2.0])}, "axes": ("sample",),
            "coordinates": {"sample": ("s1", "s2")}, "units": {"P1": "mM"},
        }
        numeric = {"parameters": {"response": 1000.0, "sigma": 0.3}}
        converted = {"parameters": {
            "response": {"value": 1.0, "unit": "1/uM"},
            "sigma": {"value": 0.3, "unit": "1"},
        }}
        first = observe_intensity(kernel, simulation, numeric, 17)
        second = observe_intensity(kernel, simulation, converted, 17)
        np.testing.assert_allclose(first.values, second.values, rtol=0.0, atol=0.0)
        observed = {"values": np.asarray([900.0, 2100.0]), "axes": ("sample",), "unit": "1"}
        self.assertAlmostEqual(
            log_prob(kernel, observed, dict(simulation, **numeric)).total,
            log_prob(kernel, observed, dict(simulation, **converted)).total,
            places=12,
        )

    def setUp(self):
        super().setUp()
        self.example = real_proteome_case(PROTEOME, self.workdir)
        self.bundle = cw.inject_intensity_omics_constraints(
            self.example.binding, self.example.dataset, reduce_axes=("state_ref", "sample"),
        )
        dataset = self.example.dataset
        kernel = self.example.kernel
        axes = tuple(kernel.observed_axes)
        base_shape = dataset.values.shape[1:] if len(kernel.state_refs) > 1 else dataset.values.shape
        self.simulation = {
            "states": {ref: np.ones(base_shape) for ref in kernel.state_refs},
            "axes": axes,
            "coordinates": {axis: dataset.coordinates[axis] for axis in axes},
            "units": {ref: "mM" for ref in kernel.state_refs},
            "model_digest": self.example.binding.model_digest,
            "problem_digest": self.example.binding.problem_digest,
        }

    def test_direct_intensity_cache_reuses_only_matching_latent_evidence(self):
        evaluated = cw.evaluate_intensity_omics_constraints(self.bundle, simulation=self.simulation)
        reused = cw.evaluate_intensity_omics_constraints(
            self.bundle, simulation=self.simulation, likelihood=evaluated.likelihood,
        )
        self.assertEqual(evaluated.summary["likelihood_evaluation_count"], 1)
        self.assertEqual(reused.summary["likelihood_evaluation_count"], 0)
        self.assertEqual(reused.likelihood.contribution_id, evaluated.likelihood.contribution_id)

        stale = dict(self.simulation)
        first_ref = self.example.kernel.state_refs[0]
        stale["states"] = dict(self.simulation["states"])
        stale["states"][first_ref] = np.asarray(stale["states"][first_ref]) + 1.0
        self.assertContractCode(
            "E-REF-001", cw.evaluate_intensity_omics_constraints,
            self.bundle, simulation=stale, likelihood=evaluated.likelihood,
        )

    def test_direct_intensity_cache_rejects_missing_evidence_and_wrong_type(self):
        evaluated = cw.evaluate_intensity_omics_constraints(self.bundle, simulation=self.simulation)
        self.assertContractCode(
            "E-REF-001", cw.evaluate_intensity_omics_constraints,
            self.bundle, likelihood=evaluated.likelihood,
        )
        self.assertContractCode(
            "E-SCHEMA-001", cw.evaluate_intensity_omics_constraints,
            self.bundle, simulation=self.simulation, likelihood=object(),
        )


class RealBindingTests(IntensityCase):
    def test_proteome_panel_binds_with_declared_censoring_and_closed_gates(self):
        example = real_proteome_case(PROTEOME, self.workdir)
        dataset = example.dataset

        self.assertEqual(dataset.axes, ("state_ref", "sample", "analyte"))
        self.assertEqual(dataset.shape, (8, 9, 1))
        self.assertEqual(dataset.semantics, "protein_intensity")
        self.assertEqual(dataset.n_valid, 54)
        self.assertEqual(dataset.n_missing, 18)
        self.assertEqual(dataset.missing_reasons, ("below_detection_limit",))
        self.assertEqual(example.kernel.operator_ref["detection_limit"], 29783.0)
        self.assertEqual(dataset.descriptive_statistics["evidence_scope"], "descriptive_only_not_dynamics_validation")

        readiness = example.readiness
        self.assertTrue(readiness["observation_binding_ready"])
        self.assertFalse(readiness["simulation_ready"])
        self.assertFalse(readiness["fit_ready"])
        self.assertFalse(readiness["identify_ready"])
        self.assertEqual(readiness["time_kind"], "untimed")

        spec = example.binding.observation_spec
        self.assertEqual(spec.modality, "proteomics")
        self.assertEqual(spec.observation_operator["operator_type"], "instrument_response")
        self.assertEqual(spec.likelihood["family"], "lognormal")
        self.assertEqual(spec.identifiability["identifiable_parameter_refs"], ())
        for claim in PROTEOME_NONIDENTIFIABLE:
            self.assertIn(claim, spec.identifiability["nonidentifiable_claims"])

    def test_metabolome_panel_binds_as_relative_intensity_without_censoring(self):
        example = real_metabolome_case(METABOLOME, self.workdir)
        dataset = example.dataset

        self.assertEqual(dataset.shape, (8, 6, 1))
        self.assertEqual(dataset.semantics, "metabolite_relative_intensity")
        self.assertEqual(dataset.n_missing, 0)
        self.assertIsNone(example.kernel.operator_ref["detection_limit"])
        self.assertEqual(example.binding.observation_spec.modality, "metabolomics")
        self.assertIn(
            "flux_from_static_concentration",
            example.binding.observation_spec.identifiability["nonidentifiable_claims"],
        )
        self.assertFalse(example.readiness["fit_ready"])

    def test_declared_model_has_continuous_states_and_unbound_kinetics(self):
        model = declared_concentration_model(("P1", "P2"), ("P1", "P2"), entity_type="protein")

        self.assertTrue(cw.validate_model(model).ok)
        for variable in model.variables:
            self.assertEqual(variable.unit, "mM")
            self.assertEqual(variable.domain, "nonnegative_real")
        for channel in model.channels:
            self.assertEqual(channel.rate_dag, {"type": "registered", "version": "1"})

    def test_cases_reject_overreaching_claims(self):
        self.assertContractCode(
            "E-CLAIM-001", real_proteome_case, PROTEOME, self.workdir,
            intended_claims=("absolute_concentration",),
        )
        self.assertContractCode(
            "E-CLAIM-001", real_metabolome_case, METABOLOME, self.workdir,
            nonidentifiable_claims=("unique_dynamics",),
        )

    def test_explicit_empty_nonidentifiable_list_is_rejected(self):
        self.assertContractCode(
            "E-CLAIM-001", real_proteome_case, PROTEOME, self.workdir,
            nonidentifiable_claims=(),
        )

    def test_cases_replay_deterministically(self):
        first = real_proteome_case(PROTEOME, self.workdir / "a")
        second = real_proteome_case(PROTEOME, self.workdir / "b")

        self.assertEqual(first.panel.panel_digest, second.panel.panel_digest)
        self.assertEqual(first.snapshot.snapshot_digest, second.snapshot.snapshot_digest)
        np.testing.assert_array_equal(first.dataset.values, second.dataset.values)
        np.testing.assert_array_equal(first.dataset.missing_mask, second.dataset.missing_mask)

    def test_declared_response_hypotheses_are_recorded_not_identified(self):
        example = real_proteome_case(PROTEOME, self.workdir)
        self.assertEqual(example.kernel.operator_ref["response_scale"], DECLARED_RESPONSE_SCALE)
        self.assertEqual(example.kernel.operator_ref["sigma"], DECLARED_SIGMA)
        parameters = example.binding.observation_spec.observation_operator["parameters"]
        self.assertEqual(parameters["response_scale"], "declared hypothesis")
        self.assertIn("calibration_refs", parameters)


class PhysicalTimeRealDataTests(IntensityCase):
    def test_cross_sectional_time_course_preserves_source_values_and_closed_gates(self):
        example = real_metabolome_time_case(TIME_METABOLOME, self.workdir)
        dataset = example.dataset
        analytes, samples, source_values = independent_tsv_values(TIME_METABOLOME / "intensities.tsv")

        self.assertEqual(dataset.axes, ("state_ref", "time", "analyte"))
        self.assertEqual(dataset.shape, (8, 3, 1))
        self.assertEqual(dataset.coordinates["time"], (6.0, 24.0, 38.0))
        self.assertEqual(analytes, list(example.panel.state_refs))
        self.assertEqual(samples, list(example.panel.sample_ids))
        np.testing.assert_array_equal(dataset.values[:, :, 0], source_values)
        self.assertEqual(example.problem.output_grid, (6.0, 24.0, 38.0))
        self.assertEqual(
            example.binding.observation_spec.design["source_sample_ids"], tuple(samples),
        )
        self.assertIn("cross-sectional", example.binding.observation_spec.design["independence"])
        self.assertEqual(example.readiness["time_kind"], "physical")
        self.assertEqual(example.readiness["n_time_slices"], 3)
        self.assertTrue(example.readiness["observation_binding_ready"])
        for gate in ("simulation_ready", "fit_ready", "identify_ready"):
            self.assertFalse(example.readiness[gate])

    def test_physical_time_does_not_authorize_dynamic_claims(self):
        for claim in ("absolute_rate", "individual_trajectory", "reaction_flux"):
            with self.subTest(claim=claim):
                self.assertContractCode(
                    "E-CLAIM-001", real_metabolome_time_case, TIME_METABOLOME, self.workdir,
                    intended_claims=(claim,),
                )

    def test_duplicate_replicate_times_and_pseudotime_are_rejected(self):
        example = real_metabolome_case(METABOLOME, self.workdir)
        self.assertContractCode(
            "E-TIME-001", write_intensity_npz, example.panel, self.workdir / "duplicate-time.npz",
            physical_times=(6.0, 6.0, 24.0, 24.0, 38.0, 38.0),
        )
        for declaration in (
            {"kind": "physical", "values_ref": "time", "unit": "h", "origin": "source", "values": (6.0, 6.0, 38.0)},
            {"kind": "pseudotime", "values_ref": "time", "values": (1.0, 2.0, 3.0)},
        ):
            self.assertContractCode(
                "E-TIME-001", validate_intensity_declarations,
                intended_claims=INTENSITY_ALLOWED_CLAIMS,
                nonidentifiable_claims=METABOLOME_NONIDENTIFIABLE,
                mandatory_nonidentifiable=METABOLOME_NONIDENTIFIABLE,
                time=declaration,
            )


class LoaderRejectionTests(IntensityCase):
    def setUp(self):
        super().setUp()
        self.example = real_proteome_case(PROTEOME, self.workdir)
        self.binding = self.example.binding

    def rewrite(self, arrays: dict) -> Path:
        path = self.workdir / "rewritten.npz"
        np.savez(path, **arrays)
        return path

    def base_arrays(self) -> dict:
        with np.load(self.example.path, allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}

    def test_digest_mismatch_is_rejected(self):
        arrays = self.base_arrays()
        arrays["values"] = arrays["values"] * 2.0
        path = self.rewrite(arrays)
        self.assertContractCode("E-REF-001", load_intensity_data, self.binding, path)

    def test_integer_counts_are_not_intensities(self):
        arrays = self.base_arrays()
        arrays["values"] = np.asarray(arrays["values"], dtype=np.int64)
        path = self.rewrite(arrays)
        updated = dataclasses.replace(self.binding, dataset_ref={
            "uri": path.resolve().as_uri(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "media_type": "application/x-npz",
        })
        self.assertContractCode("E-OBS-001", load_intensity_data, updated, path)

    def test_observed_value_below_the_detection_limit_is_rejected(self):
        arrays = self.base_arrays()
        arrays["values"][0, 0, 0] = 10.0
        path = self.rewrite(arrays)
        updated = dataclasses.replace(self.binding, dataset_ref={
            "uri": path.resolve().as_uri(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "media_type": "application/x-npz",
        })
        self.assertContractCode("E-OBS-001", load_intensity_data, updated, path)

    def test_imputed_value_under_a_non_censoring_mask_is_rejected(self):
        arrays = self.base_arrays()
        arrays["missing_mask"][0, 0, 0] = True
        arrays["missing_reason"][0, 0, 0] = "not_reported"
        path = self.rewrite(arrays)
        updated = dataclasses.replace(self.binding, dataset_ref={
            "uri": path.resolve().as_uri(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "media_type": "application/x-npz",
        })
        self.assertContractCode("E-OBS-001", load_intensity_data, updated, path)

    def test_semantics_mismatch_is_rejected(self):
        arrays = self.base_arrays()
        arrays["semantics"] = np.asarray("metabolite_relative_intensity")
        path = self.rewrite(arrays)
        updated = dataclasses.replace(self.binding, dataset_ref={
            "uri": path.resolve().as_uri(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "media_type": "application/x-npz",
        })
        self.assertContractCode("E-REF-001", load_intensity_data, updated, path)


if __name__ == "__main__":
    unittest.main()
