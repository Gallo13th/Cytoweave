"""Stage-G real-data provenance and truthful NO_GO tests.

The pinned PLOS Biology 6/24/38 h ``dsGFP`` control LC-MS peak areas are from
*Anopheles gambiae* embryos (NCBI taxon ``7165``).  The fixed Rhea 2026_04
pyrimidine slice is independent *Drosophila melanogaster* structural evidence
(UniProt taxon ``7227``).  These tests pin the corrected contract:

* the **species-neutral observation analysis** verifies the pinned bytes, the
  exact four-state analyte/ChEBI map, the explicit unmapped analytes, the
  physical 6/24/38 h ``dsGFP`` control axis and the verbatim peak areas;
* its report records the data organism (Anopheles, 7165) and the structure
  organism (Drosophila, 7227) separately, never conflates them, and reports
  ``integration_decision = NO_GO`` with the ``cross_taxon_binding`` blocker;
* the **binding entrypoint** hard-rejects the crossing with ``E-CONTEXT-001``
  *before any binding*, so no false success is possible;
* the independent Drosophila structure itself stays a legitimate, untouched
  structural analysis.

No test fits, simulates, identifies or binds an observation across taxa.
"""

from __future__ import annotations

import dataclasses
import contextlib
import json
import shutil
import tempfile
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

import cytoweave as cw
from cytoweave import stage_g_rhea as g1
from cytoweave import stage_g_real_data as real
from cytoweave.intensity_source import IntensityTableSnapshot


FIXTURE = real.default_stage_g_real_data_fixture()
BINDING_SYMBOLS = (
    "bind_observation",
    "bind_problem",
    "attach_observation_data",
    "load_intensity_data",
)


def contract_codes(error: cw.ContractError) -> set[str]:
    return {item.code for item in error.report.errors}


class ObservationAnalysisCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.work = Path(cls._temporary.name) / "work"
        cls.analysis = real.build_stage_g_real_data_observation(
            work_directory=cls.work,
        )
        cls.report = cls.analysis.report

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def assertContractCode(self, code: str, function, *args, **kwargs):
        with self.assertRaises(cw.ContractError) as caught:
            function(*args, **kwargs)
        self.assertIn(code, contract_codes(caught.exception))
        return caught.exception


class ProvenanceTests(ObservationAnalysisCase):
    def test_data_organism_is_anopheles_gambiae_and_not_drosophila(self) -> None:
        report = self.report
        self.assertEqual(report.data_organism, "Anopheles gambiae")
        self.assertEqual(report.data_organism_common_name, "African malaria mosquito")
        self.assertEqual(report.data_taxon_id, 7165)
        self.assertEqual(report.data_context_id, real.G1_REAL_DATA_CONTEXT_ID)
        self.assertEqual(
            report.data_context_id, "anopheles-gambiae-embryo-plos-biology-3002960",
        )
        self.assertEqual(report.data_condition, "dsGFP control")
        self.assertIn("Anopheles gambiae", report.data_citation)
        self.assertIn("10.1371/journal.pbio.3002960", report.data_citation)
        self.assertNotIn("Drosophila", report.data_organism)
        self.assertNotEqual(report.data_taxon_id, 7227)

    def test_structure_organism_is_independent_drosophila_evidence(self) -> None:
        report = self.report
        self.assertEqual(report.structure_organism, "Drosophila melanogaster")
        self.assertEqual(report.structure_taxon_id, 7227)
        self.assertEqual(
            report.structure_taxon_id, real.G1_REAL_DATA_STRUCTURE_TAXON_ID,
        )
        self.assertEqual(report.rhea_release, g1.G1_RELEASE)
        self.assertEqual(report.rhea_snapshot_sha256, g1.G1_SNAPSHOT_DIGEST)
        self.assertEqual(
            report.rhea_reaction_ids,
            ("RHEA:19890", "RHEA:24401", "RHEA:25099"),
        )
        self.assertEqual(
            report.rhea_projection_digest, self.analysis.projection.projection_digest,
        )
        self.assertEqual(
            report.rhea_entity_map_digest, self.analysis.projection.map_digest,
        )
        self.assertNotEqual(report.data_taxon_id, report.structure_taxon_id)

    def test_cross_taxon_check_blocks_binding_without_a_species_claim(self) -> None:
        report = self.report
        cross = dict(report.cross_taxon)
        self.assertEqual(cross["data_taxon_id"], 7165)
        self.assertEqual(cross["structure_taxon_id"], 7227)
        self.assertFalse(cross["same_taxon"])
        self.assertTrue(cross["binding_refused"])
        self.assertEqual(cross["code"], "E-CONTEXT-001")
        self.assertEqual(report.integration_decision, "NO_GO")
        self.assertEqual(
            report.integration_blockers, (real.G1_REAL_DATA_CROSS_TAXON_BLOCKER,),
        )
        # The report never claims the observations are Drosophila.
        payload_text = json.dumps(report.to_dict(), ensure_ascii=False)
        self.assertNotIn('"data_organism": "Drosophila', payload_text)


class SourceByteTests(ObservationAnalysisCase):
    def test_data_source_bytes_and_licence_are_pinned(self) -> None:
        report = self.report
        self.assertEqual(report.data_snapshot_id, real.G1_REAL_DATA_SOURCE_ID)
        self.assertEqual(report.data_provider, real.G1_REAL_DATA_PROVIDER)
        self.assertEqual(report.data_license, real.G1_REAL_DATA_LICENSE)
        self.assertEqual(report.data_dataset_url, real.G1_REAL_DATA_DATASET_URL)
        self.assertEqual(
            report.data_manifest_sha256, real.G1_REAL_DATA_MANIFEST_SHA256,
        )
        self.assertEqual(
            dict(report.data_source_files), dict(real.G1_REAL_DATA_SOURCE_FILES),
        )
        self.assertEqual(
            dict(report.data_subset_files), dict(real.G1_REAL_DATA_SUBSET_FILES),
        )
        self.assertIsInstance(self.analysis.snapshot, IntensityTableSnapshot)
        self.assertTrue(self.analysis.path.is_file())
        self.assertEqual(report.dataset_sha256, self.analysis.dataset_ref["sha256"])
        self.assertTrue(report.dataset_uri.startswith("file://"))
        self.assertTrue(report.dataset_uri.endswith(".npz"))

    def test_observation_npz_digest_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as other:
            second = real.build_stage_g_real_data_observation(
                work_directory=Path(other) / "work",
            )
        self.assertEqual(self.report.report_digest, second.report.report_digest)
        self.assertEqual(self.report.dataset_sha256, second.report.dataset_sha256)
        self.assertNotEqual(self.report.dataset_uri, second.report.dataset_uri)


class MappingTests(ObservationAnalysisCase):
    def test_exact_four_state_mapping_carries_chebi_and_source_rows(self) -> None:
        mapping = self.report.mapping
        self.assertEqual(
            tuple(item.state_id for item in mapping),
            ("UMP", "UDP", "UTP", "UDP_glucose"),
        )
        self.assertEqual(
            tuple(item.qualified_state_id for item in mapping),
            real.G1_REAL_DATA_QUALIFIED_STATE_IDS,
        )
        self.assertEqual(
            tuple(item.rhea_analyte for item in mapping),
            ("UMP", "UDP", "UTP", "UDP- glucose"),
        )
        expected_chebi = {
            "UMP": "CHEBI:57865",
            "UDP": "CHEBI:58223",
            "UTP": "CHEBI:46398",
            "UDP- glucose": "CHEBI:58885",
        }
        for item in mapping:
            with self.subTest(state=item.state_id):
                self.assertEqual(item.chebi_id, expected_chebi[item.rhea_analyte])
                self.assertEqual(item.source_analyte_id, item.rhea_analyte)
                self.assertEqual(item.source_analyte_name, item.rhea_analyte)
                self.assertIn("exact Rhea", item.evidence)
                self.assertIn(item.chebi_id, item.evidence)
        self.assertEqual(tuple(item.source_row for item in mapping), (4, 7, 6, 5))

    def test_entity_map_is_versioned_and_uses_qualified_state_ids(self) -> None:
        entity_map = self.analysis.entity_map
        self.assertEqual(entity_map.map_version, real.G1_REAL_DATA_ENTITY_MAP_VERSION)
        self.assertEqual(
            tuple(entry.entity_id for entry in entity_map.entries),
            real.G1_REAL_DATA_QUALIFIED_STATE_IDS,
        )
        self.assertEqual(
            tuple(entry.analyte_id for entry in entity_map.entries),
            real.G1_REAL_DATA_MAPPED_ANALYTES,
        )
        for entry in entity_map.entries:
            self.assertEqual(entry.entity_type, "metabolite")
            self.assertEqual(entry.compartment, "cytosol")
        self.assertEqual(self.report.entity_map_digest, entity_map.map_digest)

    def test_unmapped_analytes_are_explicit_not_silently_dropped(self) -> None:
        unmapped = self.report.unmapped
        self.assertEqual(
            tuple(item.analyte for item in unmapped),
            real.G1_REAL_DATA_UNMAPPED_ANALYTES,
        )
        self.assertEqual(tuple(item.source_row for item in unmapped), (0, 1, 2, 3))
        for item in unmapped:
            self.assertEqual(item.reason, real.G1_REAL_DATA_UNMAPPED_REASON)
            self.assertIn("non-connection is not evidence", item.reason)
        accounted = {item.source_row for item in self.report.mapping} | {
            item.source_row for item in unmapped
        }
        self.assertEqual(accounted, set(range(len(self.analysis.table.analyte_ids))))


class AxisAndValueTests(ObservationAnalysisCase):
    def test_physical_time_axis_keeps_control_samples_and_origin(self) -> None:
        report = self.report
        self.assertEqual(report.times, real.G1_REAL_DATA_TIMES)
        self.assertEqual(report.time_unit, real.G1_REAL_DATA_TIME_UNIT)
        self.assertEqual(report.time_origin, real.G1_REAL_DATA_TIME_ORIGIN)
        self.assertEqual(report.time_design, real.G1_REAL_DATA_TIME_DESIGN)
        self.assertEqual(report.sample_ids, real.G1_REAL_DATA_SAMPLES)
        self.assertTrue(all("dsGFP" in sample for sample in report.sample_ids))
        self.assertFalse(any("dsTL2" in sample for sample in report.sample_ids))
        self.assertIn("not an individual trajectory", report.time_design)

    def test_observed_values_are_the_source_peak_areas_verbatim(self) -> None:
        panel = self.analysis.panel
        table = self.analysis.table
        self.assertEqual(panel.values.shape, (4, 3))
        self.assertTrue(np.all(np.isfinite(panel.values)))
        self.assertTrue(np.all(panel.values > 0.0))
        self.assertEqual(int(np.count_nonzero(panel.missing_mask)), 0)
        self.assertIsNone(panel.detection_limit)
        rows = [item.source_row for item in self.report.mapping]
        np.testing.assert_array_equal(panel.values, table.values[rows])
        self.assertEqual(
            tuple(panel.state_refs), real.G1_REAL_DATA_QUALIFIED_STATE_IDS,
        )

    def test_thresholds_are_preregistered_and_reported(self) -> None:
        thresholds = dict(self.report.thresholds)
        self.assertEqual(thresholds["required_mapped_states"], 4)
        self.assertEqual(thresholds["required_unmapped_analytes"], 4)
        self.assertEqual(thresholds["required_time_slices"], 3)
        self.assertEqual(thresholds["required_source_rows"], 8)
        self.assertEqual(thresholds["minimum_positive_values"], 12)
        self.assertEqual(thresholds["maximum_missing_values"], 0)
        observed_gate = next(
            gate for gate in self.report.gates
            if gate.gate_id == "G1-REAL-OBSERVED-VALUES"
        )
        self.assertEqual(observed_gate.actual["n_values"], 12)


class GateAndDecisionTests(ObservationAnalysisCase):
    def test_observation_report_has_the_ten_gates_and_closed_readiness(self) -> None:
        gate_ids = tuple(gate.gate_id for gate in self.report.gates)
        self.assertEqual(
            gate_ids,
            (
                "G1-REAL-RHEA-STRUCTURE",
                "G1-REAL-SOURCE-IDENTITY",
                "G1-REAL-PHYSICAL-TIME",
                "G1-REAL-ENTITY-MAP",
                "G1-REAL-UNMAPPED-ANALYTES",
                "G1-REAL-OBSERVED-VALUES",
                "G1-REAL-SOURCE-BYTES",
                "G1-REAL-CLAIMS",
                "G1-REAL-READINESS",
                "G1-REAL-CALIBRATION",
            ),
        )
        self.assertTrue(self.report.ok)
        self.assertTrue(self.report.observation_analysis_ready)
        self.assertFalse(self.report.observation_binding_ready)
        self.assertFalse(self.report.simulation_ready)
        self.assertFalse(self.report.fit_ready)
        self.assertFalse(self.report.identify_ready)
        self.assertEqual(
            self.report.readiness["observation_analysis_ready"], True,
        )
        blocking = {gate.gate_id for gate in self.report.blocking_gates}
        self.assertNotIn("G1-REAL-CALIBRATION", blocking)
        self.assertEqual(
            {gate.gate_id: gate.status.value for gate in self.report.gates}[
                "G1-REAL-CALIBRATION"
            ],
            "NOT_TESTABLE",
        )

    def test_claim_scope_is_restricted_to_distribution_fit(self) -> None:
        payload = self.report.to_dict()
        self.assertEqual(payload["integration_decision"], "NO_GO")
        self.assertEqual(
            real.G1_REAL_DATA_INTENDED_CLAIMS, ("distribution_fit",),
        )
        claims_gate = next(
            gate for gate in self.report.gates if gate.gate_id == "G1-REAL-CLAIMS"
        )
        self.assertEqual(
            tuple(claims_gate.actual["intended_claims"]), ("distribution_fit",),
        )
        self.assertEqual(tuple(claims_gate.actual["identifiable_parameter_refs"]), ())
        self.assertNotIn('"decision": "GO"', json.dumps(payload))
        for claim in (
            "absolute_concentration",
            "absolute_rate",
            "absolute_flux",
            "unique_dynamics",
            "individual_trajectory",
            "mechanism_or_causality",
            "real_data_parameter_fit",
            "global_identifiability",
        ):
            with self.subTest(claim=claim):
                self.assertIn(claim, real.G1_REAL_DATA_DISABLED_CLAIMS)

    def test_report_serialization_and_documented_markdown(self) -> None:
        payload = self.report.to_dict()
        self.assertEqual(payload["schema"], real.STAGE_G_REAL_DATA_OBSERVATION_SCHEMA)
        self.assertEqual(payload["integration_decision"], "NO_GO")
        self.assertEqual(payload["data"]["organism"], "Anopheles gambiae")
        self.assertEqual(payload["data"]["taxon_id"], 7165)
        self.assertEqual(payload["rhea"]["organism"], "Drosophila melanogaster")
        self.assertEqual(payload["rhea"]["taxon_id"], 7227)
        self.assertIn("report_digest", payload)
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        self.assertEqual(
            json.loads(self.report.to_json())["report_digest"],
            self.report.report_digest,
        )
        markdown = self.report.to_markdown()
        for gate in self.report.gates:
            self.assertIn(gate.gate_id, markdown)
        self.assertIn(real.STAGE_G_REAL_DATA_OBSERVATION_SCHEMA, markdown)
        self.assertIn("NO_GO", markdown)
        self.assertIn("Anopheles gambiae", markdown)
        self.assertIn("Drosophila melanogaster", markdown)
        convenience = real.stage_g_real_data_observation_report(work_directory=self.work)
        self.assertEqual(convenience["report_digest"], self.report.report_digest)


class CrossTaxonRejectionTests(unittest.TestCase):
    """The binding entrypoint is a truthful NO_GO, not a hidden success."""

    def test_integration_hard_rejects_with_e_context_001(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(cw.ContractError) as caught:
                real.build_stage_g_real_data_integration(
                    work_directory=Path(temporary) / "work",
                )
        self.assertIn("E-CONTEXT-001", contract_codes(caught.exception))
        diagnostics = caught.exception.report.errors
        self.assertTrue(
            any("gates/G1-REAL-CROSS-TAXON" in str(item.path) for item in diagnostics),
            [item.path for item in diagnostics],
        )
        rendered = json.dumps(
            [
                {"expected": str(item.expected), "actual": str(item.actual)}
                for item in diagnostics
            ],
            ensure_ascii=False,
        )
        self.assertIn("7165", rendered)
        self.assertIn("7227", rendered)

    def test_rejection_happens_before_any_binding_call(self) -> None:
        mocks: dict[str, mock.Mock] = {}
        with tempfile.TemporaryDirectory() as temporary:
            with contextlib.ExitStack() as stack:
                for name in BINDING_SYMBOLS:
                    mocks[name] = mock.Mock(name=name)
                    stack.enter_context(mock.patch.object(real, name, mocks[name]))
                with self.assertRaises(cw.ContractError) as caught:
                    real.build_stage_g_real_data_integration(
                        work_directory=Path(temporary) / "work",
                    )
        for name, patched in mocks.items():
            patched.assert_not_called()
        self.assertIn("E-CONTEXT-001", contract_codes(caught.exception))

    def test_legacy_report_helper_does_not_return_a_false_success(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(cw.ContractError) as caught:
                real.stage_g_real_data_report(
                    work_directory=Path(temporary) / "work",
                )
        self.assertIn("E-CONTEXT-001", contract_codes(caught.exception))

    def test_integration_does_not_write_a_bound_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary) / "work"
            with self.assertRaises(cw.ContractError):
                real.build_stage_g_real_data_integration(work_directory=work)
            # Only the species-neutral observation NPZ may exist; no library and
            # no report claiming a successful observation binding is produced.
            self.assertFalse((work / "observation.json").exists())
            self.assertFalse((work / "integration.json").exists())


class ObservationRejectionTests(ObservationAnalysisCase):
    def test_manifest_digest_drift_is_rejected(self) -> None:
        self.assertContractCode(
            "E-REF-001",
            real.build_stage_g_real_data_observation,
            work_directory=self.work,
            expected_data_manifest_sha256="0" * 64,
        )

    def test_source_subset_byte_drift_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Path(temporary) / "fixture"
            shutil.copytree(FIXTURE, fixture)
            table = fixture / "intensities.tsv"
            table.write_text(
                table.read_text(encoding="utf-8").replace(
                    "5174418.55348696", "9999999.0", 1,
                ),
                encoding="utf-8",
            )
            self.assertContractCode(
                "E-REF-001",
                real.build_stage_g_real_data_observation,
                fixture_directory=fixture,
                work_directory=self.work,
                expected_source_digests=dict(real.G1_REAL_DATA_SUBSET_FILES),
            )

    def test_manifest_catalogue_drift_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Path(temporary) / "fixture"
            shutil.copytree(FIXTURE, fixture)
            manifest = fixture / "snapshot.json"
            manifest.write_text(
                manifest.read_text(encoding="utf-8").replace(
                    '"CC BY 4.0"', '"CC BY 4.0 (modified)"', 1,
                ),
                encoding="utf-8",
            )
            self.assertContractCode(
                "E-REF-001",
                real.build_stage_g_real_data_observation,
                fixture_directory=fixture,
                work_directory=self.work,
            )

    def test_relabelling_the_observation_organism_is_rejected(self) -> None:
        # The report constructor refuses a GO decision for this cross-taxon source.
        with self.assertRaises(cw.ContractError) as caught:
            dataclasses.replace(self.report, integration_decision="GO")
        self.assertIn("E-CLAIM-001", contract_codes(caught.exception))
        with self.assertRaises(cw.ContractError) as caught:
            dataclasses.replace(
                self.report,
                data_organism="Drosophila melanogaster",
                data_taxon_id=7227,
            )
        self.assertIn("E-CONTEXT-001", contract_codes(caught.exception))

    def test_time_or_sample_declaration_drift_is_rejected(self) -> None:
        self.assertContractCode(
            "E-TIME-001",
            real.build_stage_g_real_data_observation,
            work_directory=self.work,
            expected_times=(6.0, 24.0, 39.0),
        )
        self.assertContractCode(
            "E-TIME-001",
            real.build_stage_g_real_data_observation,
            work_directory=self.work,
            expected_samples=("dsGFP_6h_Rep 1", "dsGFP_24h_Rep 2", "dsGFP_38h_Rep 1"),
        )

    def test_rhea_identity_drift_is_rejected(self) -> None:
        self.assertContractCode(
            "E-REF-001",
            real.build_stage_g_real_data_observation,
            work_directory=self.work,
            expected_rhea_digest="0" * 64,
        )

    def test_response_hypotheses_must_be_finite_and_positive(self) -> None:
        for value in (0.0, -1.0, float("inf"), True):
            with self.subTest(value=value):
                self.assertContractCode(
                    "E-NUM-001",
                    real.build_stage_g_real_data_observation,
                    work_directory=self.work,
                    response_scale=value,
                )
        self.assertContractCode(
            "E-NUM-001",
            real.build_stage_g_real_data_observation,
            work_directory=self.work,
            sigma=0.0,
        )

    def test_absolute_scale_claims_cannot_be_declared(self) -> None:
        for claim in ("absolute_concentration", "absolute_rate", "unique_dynamics"):
            with self.subTest(claim=claim):
                self.assertContractCode(
                    "E-CLAIM-001",
                    real.build_stage_g_real_data_observation,
                    work_directory=self.work,
                    intended_claims=(claim,),
                )


class DrosophilaStructureRemainsLegitimateTests(unittest.TestCase):
    """The independent Drosophila structural analysis is not retracted by this fix."""

    def test_rhea_structure_taxon_and_slice_are_unchanged(self) -> None:
        projection = g1.load_g1_rhea_projection()
        self.assertEqual(projection.release, "2026_04")
        self.assertEqual(projection.context_taxon_id, 7227)
        self.assertEqual(g1.G1_RELEASE, "2026_04")
        slice_ = g1.g1_assembly(projection)
        self.assertIn("rhea_pyrimidine_buffered:UMP", slice_.model.state_order)
        self.assertFalse(slice_.readiness.get("simulation_ready", False))
        self.assertFalse(slice_.readiness.get("fit_ready", False))
        self.assertFalse(slice_.readiness.get("identify_ready", False))
        self.assertFalse(slice_.readiness.get("real_kinetics_claimed", True))


if __name__ == "__main__":
    unittest.main()
