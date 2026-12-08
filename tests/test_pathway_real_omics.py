"""Stage E real-omics demonstration contracts.

The demonstration attaches real data to real pathway modules through the Stage E
pipeline: Reactome snapshots adapted by the E2 adapter, declared modules for the
layers a database cannot supply, E0/E1 assembly, and real observation bindings
evaluated through the mixed count/intensity joint route.

No test asserts absolute concentrations, molecule numbers, rates, fluxes or any
fitted quantity; every readiness gate must stay closed.
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np

import cytoweave as cw
from cytoweave.pathway_real_omics_examples import (
    ANOPHELES_CONTEXT_ID,
    ANOPHELES_ORGANISM,
    ANOPHELES_TAXON_ID,
    DROSOPHILA_CONTEXT_ID,
    HELA_CONTEXT_ID,
    PBMC_ADT_TARGETS,
    PBMC_CONTEXT_ID,
    PBMC_GENES,
    anopheles_assembly,
    anopheles_metabolome_case,
    cross_context_inputs,
    declared_latent_simulations,
    declared_metabolite_module,
    declared_transcription_module,
    drosophila_assembly,
    drosophila_metabolome_case,
    evaluate_declared_latents,
    hela_assembly,
    hela_proteome_case,
    hela_reactome_modules,
    pbmc_assembly,
    pbmc_joint_case,
    pbmc_reactome_module,
)
from cytoweave.real_joint_omics import inject_real_joint_omics_constraints


ROOT = Path(__file__).resolve().parents[1]


class RealDemoCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="stage-e-real-")
        self.workdir = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def assertContractCode(self, code, function, *args, **kwargs):
        with self.assertRaises(cw.ContractError) as caught:
            function(*args, **kwargs)
        self.assertIn(code, {item.code for item in caught.exception.report.errors})
        return caught.exception


class ModuleTests(RealDemoCase):
    def test_reactome_modules_are_adapted_from_pinned_snapshots(self):
        module = pbmc_reactome_module()

        self.assertEqual(module.module_id, "pbmc_cd45_sema4d")
        self.assertEqual(
            module.model.state_order,
            ("R-HSA-197744", "R-HSA-197931", "R-HSA-373689"),
        )
        channel = module.model.channels[0]
        self.assertEqual(channel.id, "R-HSA-373746")
        self.assertEqual(channel.evidence["structure_source"], "Reactome")
        self.assertEqual(channel.evidence["structure_version"], "R-HSA-373746.2")
        self.assertEqual(channel.evidence["kinetic_evidence"].evidence_level, "synthetic_kinetic_assumption")

    def test_hela_modules_come_from_two_pinned_reactions(self):
        cul1, abcf1 = hela_reactome_modules()

        self.assertEqual(cul1.module_id, "cul1_skp1_fbxl5_binding")
        self.assertEqual(abcf1.module_id, "abcf1_eif2_binding")
        self.assertIn("R-HSA-174150", cul1.model.state_order)
        self.assertIn("R-HSA-5216139", abcf1.model.state_order)

    def test_declared_modules_carry_declared_evidence_only(self):
        module = declared_transcription_module(PBMC_GENES)

        self.assertEqual(module.validation["status"], "declared_contract_structure")
        self.assertTrue(module.entity_map_ref["version"])
        self.assertEqual(module.evidence[0].evidence_level, "declared_contract_structure")
        self.assertIn("no database evidence is claimed", module.evidence[0].statement)

    def test_declared_metabolite_module_declares_structure_only(self):
        module = declared_metabolite_module((("creatinine", "Creatinine"),))

        self.assertEqual(module.model.state_order, ("creatinine",))
        self.assertEqual(module.validation["kinetics"].split(";")[0], "declared hypotheses only")

    def test_assemblies_pass_every_stage_e_check(self):
        for assembly in (pbmc_assembly(), hela_assembly(), anopheles_assembly()):
            statuses = {check.check_id: check.status.value for check in assembly.report.checks}
            self.assertEqual(set(statuses.values()), {"PASS"}, statuses)
            self.assertTrue(assembly.report.readiness["model_ready"])
            self.assertFalse(assembly.report.readiness["simulate_ready"])
            self.assertFalse(assembly.report.readiness["fit_ready"])
            self.assertFalse(assembly.report.readiness["identify_ready"])


class PbmcJointTests(RealDemoCase):
    def test_same_cell_joint_observation_of_real_counts(self):
        case = pbmc_joint_case(self.workdir)

        self.assertEqual(case.context_id, PBMC_CONTEXT_ID)
        self.assertEqual(case.bundle.modality_order, ("surface_proteomics", "transcriptomics"))

        transcriptome = case.datasets["transcriptomics"]
        self.assertEqual(transcriptome.axes, ("state_ref", "cell", "gene"))
        self.assertEqual(transcriptome.shape, (2, 200, 1))
        self.assertEqual(transcriptome.semantics, "UMI_count")
        self.assertEqual(
            transcriptome.coordinates["state_ref"],
            tuple(f"declared_transcription:{gene}" for gene, _ in PBMC_GENES),
        )

        surface = case.datasets["surface_proteomics"]
        self.assertEqual(surface.axes, ("cell", "analyte"))
        self.assertEqual(surface.shape, (200, 1))
        self.assertEqual(surface.semantics, "ADT_count")

        self.assertEqual(len(case.bundle.constraint_ids), 6)
        self.assertTrue(
            all(residual.status is cw.TestStatus.NOT_TESTABLE for residual in case.evaluation.report.residuals),
        )
        readiness = case.readiness
        self.assertTrue(readiness["model_ready"])
        self.assertFalse(readiness["simulation_ready"])
        self.assertFalse(readiness["fit_ready"])
        self.assertFalse(readiness["identify_ready"])

    def test_declared_claims_stay_distribution_level(self):
        case = pbmc_joint_case(self.workdir)

        for item in case.inputs:
            spec = item.binding.observation_spec
            self.assertEqual(spec.intended_claims, ("distribution_fit",))
            self.assertEqual(spec.identifiability["identifiable_parameter_refs"], ())
            self.assertIn("absolute_molecule_number", spec.identifiability["nonidentifiable_claims"])
            self.assertIn("instrument_response", spec.identifiability["nonidentifiable_claims"])

    def test_adt_target_mapping_is_declared_not_inferred(self):
        case = pbmc_joint_case(self.workdir)
        spec = next(
            item.binding.observation_spec for item in case.inputs if item.modality == "surface_proteomics"
        )
        entity = spec.entity_map["entities"][0]

        self.assertEqual(entity["external_ids"]["feature_id"], PBMC_ADT_TARGETS[0][0])
        self.assertEqual(entity["external_ids"]["target_accession"], PBMC_ADT_TARGETS[0][2])
        self.assertIn("not verified", entity["mapping_evidence"])

    def test_declared_latent_route_evaluates_each_likelihood_once(self):
        case = pbmc_joint_case(self.workdir)
        evaluation = evaluate_declared_latents(case)

        self.assertEqual(evaluation.summary["likelihood_route_count"], 2)
        contribution_ids = evaluation.summary["likelihood_contribution_ids"]
        self.assertEqual(len(set(contribution_ids)), 2)
        self.assertEqual(
            set(contribution_ids),
            {"pbmc_surface_adt:conditional_poisson", "pbmc_transcriptome_umi:conditional_negative_binomial"},
        )
        self.assertIsNotNone(evaluation.summary["objective_likelihood_term"])
        self.assertFalse(evaluation.summary["fit_ready"])
        self.assertFalse(evaluation.summary["identify_ready"])
        self.assertFalse(evaluation.summary["simulation_ready"])

    def test_cached_joint_likelihoods_require_the_same_calibrated_latent_evidence(self):
        case = pbmc_joint_case(self.workdir)
        evaluation = evaluate_declared_latents(case)
        simulations = declared_latent_simulations(case)
        reused = cw.evaluate_real_joint_omics_constraints(
            case.bundle, simulations=simulations, likelihoods=evaluation.likelihoods,
        )
        self.assertEqual(reused.summary["likelihood_evaluation_count"], 0)
        self.assertEqual(reused.summary["likelihood_terms"], evaluation.summary["likelihood_terms"])

        self.assertContractCode(
            "E-REF-001", cw.evaluate_real_joint_omics_constraints,
            case.bundle, likelihoods=evaluation.likelihoods,
        )
        changed = declared_latent_simulations(case, declared_count_concentration=2.0)
        self.assertContractCode(
            "E-REF-001", cw.evaluate_real_joint_omics_constraints,
            case.bundle, simulations=changed, likelihoods=evaluation.likelihoods,
        )

    def test_declared_latent_simulations_are_marked_as_hypotheses(self):
        case = pbmc_joint_case(self.workdir)
        simulations = declared_latent_simulations(case)

        self.assertEqual(set(simulations), {"surface_proteomics", "transcriptomics"})
        for simulation in simulations.values():
            self.assertTrue(simulation["declared_hypothesis"])
            self.assertEqual(simulation["model_digest"], case.bundle.summary["source_model_digest"])

    def test_declared_calibration_is_applied_to_the_latent_route(self):
        case = pbmc_joint_case(self.workdir)
        evaluation = evaluate_declared_latents(case)

        self.assertEqual(
            evaluation.summary["calibrated_modalities"], ("surface_proteomics", "transcriptomics"),
        )
        baseline = dict(evaluation.summary["likelihood_terms"])
        scaled = dict(
            evaluate_declared_latents(case, declared_count_concentration=2.0).summary["likelihood_terms"],
        )
        self.assertNotEqual(baseline, scaled)

    def test_changing_the_declared_response_changes_the_likelihood(self):
        import dataclasses

        case = pbmc_joint_case(self.workdir)
        item = next(entry for entry in case.inputs if entry.modality == "transcriptomics")
        doubled = dataclasses.replace(
            item,
            calibration=item.calibration.updated(
                response_scales={
                    ref: value * 2.0 for ref, value in item.calibration.response_scales.items()
                },
            ),
        )
        bundle = inject_real_joint_omics_constraints(
            (doubled, next(entry for entry in case.inputs if entry.modality == "surface_proteomics")),
        )
        baseline = evaluate_declared_latents(case).summary["likelihood_terms"]["transcriptomics"]
        from cytoweave.pathway_real_omics_examples import RealDemoCase

        modified = RealDemoCase(
            context_id=case.context_id,
            assembly=case.assembly,
            inputs=(doubled, next(entry for entry in case.inputs if entry.modality == "surface_proteomics")),
            bundle=bundle,
            evaluation=case.evaluation,
            datasets=case.datasets,
        )
        changed = evaluate_declared_latents(modified).summary["likelihood_terms"]["transcriptomics"]
        self.assertNotAlmostEqual(baseline, changed, places=6)

    def test_each_modality_report_holds_only_its_own_constraints(self):
        case = pbmc_joint_case(self.workdir)
        evaluation = evaluate_declared_latents(case)

        for modality, item in zip(case.bundle.modality_order, sorted(case.inputs, key=lambda entry: entry.modality)):
            added = set(case.bundle.bundles[modality].constraint_ids)
            reported = {
                residual.contribution_id for residual in evaluation.modality_evaluations[modality].report.residuals
            }
            self.assertTrue(reported <= added, (modality, reported - added))

    def test_case_replays_deterministically(self):
        # Replay in the same directory: the dataset reference carries the file URI,
        # so a different location is a different dataset reference by construction.
        first = pbmc_joint_case(self.workdir)
        second = pbmc_joint_case(self.workdir)

        self.assertEqual(first.bundle.summary["problem_digest"], second.bundle.summary["problem_digest"])
        for name in ("transcriptomics", "surface_proteomics"):
            np.testing.assert_array_equal(first.datasets[name].values, second.datasets[name].values)
            self.assertEqual(first.datasets[name].file_sha256, second.datasets[name].file_sha256)


class HelaProteomeTests(RealDemoCase):
    def test_real_intensities_bind_with_declared_censoring(self):
        case = hela_proteome_case(self.workdir)
        dataset = case.datasets["proteomics"]

        self.assertEqual(case.context_id, HELA_CONTEXT_ID)
        self.assertEqual(dataset.axes, ("state_ref", "sample", "analyte"))
        self.assertEqual(dataset.shape, (2, 9, 1))
        self.assertEqual(dataset.semantics, "protein_intensity")
        self.assertEqual(dataset.n_missing, 10)
        self.assertEqual(dataset.missing_reasons, ("below_detection_limit",))
        self.assertEqual(
            dataset.coordinates["state_ref"],
            ("cul1_skp1_fbxl5_binding:R-HSA-174150", "abcf1_eif2_binding:R-HSA-5216139"),
        )

        kernel = case.inputs[0].binding.kernel
        self.assertEqual(kernel.operator_ref["operator"], "lognormal_intensity_response")
        self.assertIsNotNone(kernel.operator_ref["detection_limit"])

    def test_protein_specific_claims_stay_non_identifiable(self):
        case = hela_proteome_case(self.workdir)
        claims = case.inputs[0].binding.observation_spec.identifiability["nonidentifiable_claims"]

        for claim in ("protein_abundance_from_mrna", "protein_activity", "absolute_concentration"):
            self.assertIn(claim, claims)
        self.assertFalse(case.readiness["fit_ready"])

    def test_observed_intensities_never_fall_below_the_limit(self):
        case = hela_proteome_case(self.workdir)
        dataset = case.datasets["proteomics"]
        limit = case.inputs[0].binding.kernel.operator_ref["detection_limit"]

        observed = dataset.values[~dataset.missing_mask]
        self.assertTrue(np.all(observed >= limit))


class AnophelesMetabolomeTests(RealDemoCase):
    def test_relative_intensity_binds_without_censoring(self):
        case = anopheles_metabolome_case(self.workdir)
        dataset = case.datasets["metabolomics"]

        self.assertEqual(case.context_id, ANOPHELES_CONTEXT_ID)
        self.assertEqual(dataset.axes, ("sample", "analyte"))
        self.assertEqual(dataset.shape, (6, 1))
        self.assertEqual(dataset.semantics, "metabolite_relative_intensity")
        self.assertEqual(dataset.n_missing, 0)
        self.assertIsNone(case.inputs[0].binding.kernel.operator_ref["detection_limit"])

    def test_data_organism_is_anopheles_gambiae_not_drosophila(self):
        self.assertEqual(ANOPHELES_ORGANISM, "Anopheles gambiae")
        self.assertEqual(ANOPHELES_TAXON_ID, 7165)
        self.assertEqual(ANOPHELES_CONTEXT_ID, "anopheles-gambiae-embryo-plos-biology-3002960")
        case = anopheles_metabolome_case(self.workdir)
        # The assembly is a declared metabolite module, not Drosophila structure.
        self.assertNotIn("drosophila", case.context_id)

    def test_deprecated_drosophila_aliases_delegate_with_a_warning(self):
        import warnings

        self.assertEqual(DROSOPHILA_CONTEXT_ID, ANOPHELES_CONTEXT_ID)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            old_assembly = drosophila_assembly()
            old_case = drosophila_metabolome_case(self.workdir)
        self.assertTrue(
            any(issubclass(item.category, DeprecationWarning) for item in caught),
            [item.category for item in caught],
        )
        self.assertEqual(old_case.context_id, ANOPHELES_CONTEXT_ID)
        self.assertEqual(
            old_assembly.model.state_order,
            anopheles_assembly().model.state_order,
        )

    def test_flux_claim_stays_non_identifiable(self):
        case = anopheles_metabolome_case(self.workdir)
        claims = case.inputs[0].binding.observation_spec.identifiability["nonidentifiable_claims"]

        self.assertIn("flux_from_static_concentration", claims)
        self.assertIn("absolute_concentration", claims)


class ContextProvenanceTests(RealDemoCase):
    """A declared context label must match the bound problem and the data design."""

    def test_hand_filled_label_cannot_override_the_problem_context(self):
        import dataclasses

        case = pbmc_joint_case(self.workdir)
        relabelled = tuple(
            dataclasses.replace(item, context_id="unrelated-context") for item in case.inputs
        )
        error = self.assertContractCode(
            "E-CONTEXT-001", inject_real_joint_omics_constraints, relabelled,
        )
        self.assertTrue(
            any("context" in str(item.path) for item in error.report.errors), error.report.errors,
        )

    def test_data_design_must_declare_the_same_context(self):
        import dataclasses

        case = pbmc_joint_case(self.workdir)
        item = case.inputs[0]
        spec = item.binding.observation_spec
        stripped = dataclasses.replace(
            item,
            binding=dataclasses.replace(
                item.binding,
                observation_spec=spec.updated(
                    design={key: value for key, value in spec.design.items() if key != "context_id"},
                ),
            ),
        )
        self.assertContractCode(
            "E-CONTEXT-001", inject_real_joint_omics_constraints, (stripped,) + tuple(case.inputs[1:]),
        )

    def test_same_cell_pairing_requires_aligned_barcodes(self):
        import dataclasses

        case = pbmc_joint_case(self.workdir)
        shifted = dataclasses.replace(case.inputs[0], pairing="same_cells")
        misaligned = dataclasses.replace(case.inputs[1], pairing="same_cells")
        # Break the barcode alignment of the second modality.
        dataset = misaligned.dataset
        broken = dataclasses.replace(
            dataset,
            coordinates={
                **dict(dataset.coordinates),
                "cell": tuple(f"other-{item}" for item in dataset.coordinates["cell"]),
            },
        )
        misaligned = dataclasses.replace(misaligned, dataset=broken)
        self.assertContractCode(
            "E-CONTEXT-001", inject_real_joint_omics_constraints, (shifted, misaligned),
        )


class ContextGateTests(RealDemoCase):
    def test_modalities_from_different_contexts_cannot_be_joined(self):
        pbmc_input, hela_input = cross_context_inputs(self.workdir)

        self.assertNotEqual(pbmc_input.context_id, hela_input.context_id)
        error = self.assertContractCode(
            "E-CONTEXT-001", inject_real_joint_omics_constraints, (pbmc_input, hela_input),
        )
        self.assertTrue(
            any("shared biological context" in str(item.expected) for item in error.report.errors),
        )

    def test_same_context_modalities_can_be_joined(self):
        case = pbmc_joint_case(self.workdir)
        contexts = {item.context_id for item in case.inputs}

        self.assertEqual(contexts, {PBMC_CONTEXT_ID})
        self.assertEqual(len(case.bundle.constraint_ids), 6)


if __name__ == "__main__":
    unittest.main()
