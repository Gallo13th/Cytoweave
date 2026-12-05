import copy
from dataclasses import replace
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import cytoweave as cw
from cytoweave.pathway_e3_examples import A_REF, B_REF, E_REF, M_REF


ROOT = Path(__file__).resolve().parents[1]
FULL_STATES = (M_REF, E_REF, A_REF, B_REF)
EXPECTED_REFS = {
    "transcriptomics": (M_REF,),
    "proteomics": (E_REF,),
    "metabolomics": (A_REF, B_REF),
}


class E3ContractCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="pathway-e3-", dir=ROOT / "working")
        self.directory = Path(self.temporary.name)
        self.case = cw.synthetic_joint_omics_case(self.directory / "default")

    def tearDown(self):
        self.temporary.cleanup()

    def assertContractCode(self, code, function, *args, **kwargs):
        with self.assertRaises(cw.ContractError) as caught:
            function(*args, **kwargs)
        self.assertIn(code, {item.code for item in caught.exception.report.errors})
        return caught.exception

    def evaluate(self, **kwargs):
        return cw.evaluate_joint_omics_constraints(self.case.bundle, **kwargs)


class JointBindingTests(E3ContractCase):
    def test_three_modalities_share_only_the_latent_reaction_core(self):
        bundle = self.case.bundle
        self.assertEqual(bundle.modality_order, ("metabolomics", "proteomics", "transcriptomics"))
        self.assertEqual(bundle.problem.model.state_order, FULL_STATES)
        self.assertEqual(bundle.problem.model.channels, bundle.source_problem.model.channels)
        self.assertEqual(bundle.problem.model.state_order, bundle.source_problem.model.state_order)
        self.assertEqual(bundle.summary["declared_likelihood_route_count"], 3)
        self.assertEqual(len(bundle.summary["added_constraint_ids"]), 9)
        for modality, refs in EXPECTED_REFS.items():
            modality_bundle = bundle.bundles[modality]
            summary = bundle.summary["data_summaries"][modality]
            self.assertEqual(modality_bundle.binding.kernel.state_refs, refs)
            self.assertEqual(summary["state_refs"], refs)
            self.assertEqual(summary["sample_design"]["sample_manifest_ref"], "synthetic-E3-sample-manifest-v1")
            self.assertIn("unique_dynamics", summary["nonidentifiable_claims"])
            self.assertIn("instrument_response", summary["nonidentifiable_claims"])
        self.assertEqual(bundle.bundles["transcriptomics"].dataset.semantics, "UMI_count")
        self.assertEqual(bundle.bundles["proteomics"].dataset.semantics, "spectral_count")
        self.assertEqual(bundle.bundles["metabolomics"].dataset.semantics, "ion_count")

    def test_reinjection_is_pure_and_replays_the_joint_digest(self):
        source = self.case.bundle.source_problem
        source_digest = source.problem_digest
        source_channels = source.model.channels
        data_digests = {
            name: item.dataset.file_sha256 for name, item in self.case.bundle.bundles.items()
        }
        repeated = cw.inject_joint_omics_constraints(self.case.inputs)
        self.assertEqual(repeated.problem.problem_digest, self.case.bundle.problem.problem_digest)
        self.assertEqual(repeated.summary, self.case.bundle.summary)
        self.assertEqual(source.problem_digest, source_digest)
        self.assertEqual(source.model.channels, source_channels)
        self.assertEqual(repeated.problem.model.channels, source_channels)
        self.assertEqual(
            {name: item.dataset.file_sha256 for name, item in repeated.bundles.items()},
            data_digests,
        )

    def test_duplicate_modality_observation_and_constraint_ids_are_rejected(self):
        duplicate_observation = tuple(self.case.inputs) + (
            replace(self.case.inputs[0], modality="duplicate_transcriptomics"),
        )
        self.assertContractCode("E-REF-001", cw.inject_joint_omics_constraints, duplicate_observation)

        duplicate_constraints = tuple(
            replace(item, prefix="shared_omics") for item in self.case.inputs[:2]
        ) + tuple(self.case.inputs[2:])
        self.assertContractCode("E-REF-001", cw.inject_joint_omics_constraints, duplicate_constraints)

    def test_common_problem_digest_and_correct_state_mapping_are_required(self):
        first = self.case.inputs[0]
        other_problem = first.binding.problem.updated(time_span=(0.0, 2.0))
        mismatched = (replace(first, binding=replace(first.binding, problem=other_problem)),) + tuple(self.case.inputs[1:])
        self.assertContractCode("E-REF-001", cw.inject_joint_omics_constraints, mismatched)

        wrong_layer = replace(
            first,
            calibration=replace(
                first.calibration,
                state_refs=(E_REF,),
                response_scales={E_REF: 20.0},
            ),
        )
        self.assertContractCode("E-REF-001", cw.inject_joint_omics_constraints, (wrong_layer,) + tuple(self.case.inputs[1:]))

    def test_calibration_units_and_readiness_claims_are_explicit(self):
        with self.assertRaises(cw.ContractError) as caught:
            cw.ObservationCalibration(
                "bad-response", "1", (M_REF,), "mM", "molecule", "mM",
                {M_REF: 1.0}, {"evidence_level": "synthetic"},
            )
        self.assertIn("E-UNIT-002", {item.code for item in caught.exception.report.errors})
        summary = self.case.bundle.summary
        self.assertFalse(summary["fit_ready"])
        self.assertFalse(summary["identify_ready"])
        self.assertFalse(summary["simulation_ready"])
        self.assertFalse(summary["soft_differentiable_fit_ready"])
        for claim in (
            "instrument_response_identification",
            "absolute_rate",
            "unique_dynamics",
            "reaction_flux_from_metabolite_counts",
            "cross_modality_normalized_mse",
        ):
            self.assertIn(claim, summary["disabled_claims"])


class JointEvaluationTests(E3ContractCase):
    def test_each_conditional_likelihood_enters_once_and_joint_objective_is_additive(self):
        with patch("cytoweave.omics.log_prob", wraps=cw.log_prob) as mocked:
            evaluated = self.evaluate(predictions=self.case.predictions, simulations=self.case.simulations)
        self.assertEqual(mocked.call_count, 3)
        self.assertEqual(evaluated.summary["likelihood_evaluation_count"], 3)
        self.assertEqual(evaluated.summary["likelihood_route_count"], 3)
        self.assertEqual(len(set(evaluated.summary["likelihood_contribution_ids"])), 3)
        expected_log_prob = math.fsum(item.total for item in evaluated.likelihoods.values())
        self.assertAlmostEqual(evaluated.objective.likelihood_term, -expected_log_prob)
        self.assertAlmostEqual(evaluated.objective.total, -expected_log_prob)
        self.assertEqual(len(evaluated.objective.soft_terms), 9)
        self.assertTrue(all(value == 0.0 for value in evaluated.objective.soft_terms.values()))
        for modality, item in evaluated.modality_evaluations.items():
            self.assertEqual(item.summary["likelihood_evaluation_count"], 1)
            self.assertEqual(item.summary["likelihood_route_count_in_objective"], 1)
            self.assertAlmostEqual(item.objective.likelihood_term, -item.likelihood.total)

        # A cached record is reusable only together with the latent evidence it was
        # computed from; the evaluator then verifies every bound digest.
        replayed = self.evaluate(
            predictions=self.case.predictions,
            simulations=self.case.simulations,
            likelihoods=evaluated.likelihoods,
        )
        self.assertEqual(replayed.summary["likelihood_evaluation_count"], 0)
        self.assertEqual(replayed.summary["likelihood_route_count"], 3)
        self.assertAlmostEqual(replayed.objective.total, evaluated.objective.total)
        self.assertContractCode(
            "E-REF-001", self.evaluate,
            predictions=self.case.predictions,
            likelihoods=evaluated.likelihoods,
        )

    def test_concentration_is_not_accepted_as_counts_without_calibration(self):
        binding = self.case.bundle.bundles["transcriptomics"].binding
        dataset = self.case.bundle.bundles["transcriptomics"].dataset
        self.assertContractCode(
            "E-UNIT-001", cw.log_prob,
            binding.kernel, dataset, self.case.simulations["transcriptomics"],
        )
        evaluated = self.evaluate(
            predictions=self.case.predictions,
            simulations={"transcriptomics": self.case.simulations["transcriptomics"]},
        )
        self.assertEqual(evaluated.summary["likelihood_route_count"], 1)
        self.assertIn("transcriptome_umi:conditional_poisson", evaluated.summary["likelihood_contribution_ids"])

    def test_exact_predictions_are_zero_but_missing_or_misaligned_evidence_is_untestable(self):
        exact = self.evaluate(predictions=self.case.predictions)
        self.assertEqual(exact.objective.total, 0.0)
        self.assertTrue(all(item.status is cw.TestStatus.PASS for item in exact.report.residuals))

        missing = dict(self.case.predictions)
        missing.pop("proteomics")
        absent = self.evaluate(predictions=missing)
        self.assertTrue(all(
            item.status is cw.TestStatus.NOT_TESTABLE
            for item in absent.modality_evaluations["proteomics"].report.residuals
        ))
        self.assertFalse(any(
            item.constraint_id.startswith("proteome_spectral_")
            for item in absent.report.residuals
            if item.status is cw.TestStatus.PASS
        ))

        wrong = copy.deepcopy(self.case.predictions)
        coordinates = wrong["transcriptomics"]["counts"]["coordinates"]
        coordinates["sample"] = tuple(reversed(coordinates["sample"]))
        misaligned = self.evaluate(predictions=wrong)
        self.assertTrue(all(
            item.status is cw.TestStatus.NOT_TESTABLE
            for item in misaligned.modality_evaluations["transcriptomics"].report.residuals
        ))
        self.assertTrue(all(
            item.status is cw.TestStatus.PASS
            for item in misaligned.modality_evaluations["metabolomics"].report.residuals
        ))

    def test_repeated_joint_evaluation_has_identical_summary_digest_and_numbers(self):
        first = self.evaluate(predictions=self.case.predictions, simulations=self.case.simulations)
        second = self.evaluate(predictions=self.case.predictions, simulations=self.case.simulations)
        self.assertEqual(first.evaluation_digest, second.evaluation_digest)
        self.assertEqual(cw.canonical_json(first.summary), cw.canonical_json(second.summary))
        self.assertEqual(first.objective.total, second.objective.total)
        self.assertEqual(first.summary["likelihood_contribution_ids"], second.summary["likelihood_contribution_ids"])
        for left, right in zip(first.report.residuals, second.report.residuals):
            self.assertEqual(left.contribution_id, right.contribution_id)
            np.testing.assert_array_equal(left.values, right.values)
            np.testing.assert_array_equal(left.mask, right.mask)


class TimeGateTests(E3ContractCase):
    def test_single_snapshot_and_pseudotime_fpe_remain_untestable(self):
        for time_kind, expected_reason in (
            ("physical", "one physical-time snapshot"),
            ("pseudotime", "pseudotime coordinates"),
        ):
            with self.subTest(time_kind=time_kind):
                case = cw.synthetic_joint_omics_case(
                    self.directory / time_kind,
                    time_kind=time_kind,
                    n_samples=1 if time_kind == "physical" else 4,
                    fpe_for_transcriptome=True,
                )
                evaluated = cw.evaluate_joint_omics_constraints(
                    case.bundle,
                    case.predictions,
                    results={"transcriptomics": cw.synthetic_fpe_evidence()},
                )
                block = evaluated.report.by_id("transcriptome_snapshot_fpe")
                self.assertEqual(block.status, cw.TestStatus.NOT_TESTABLE)
                self.assertIn(expected_reason, block.metadata["reason"])
                self.assertIn(expected_reason, evaluated.summary["time_gate_reasons"]["transcriptomics"])
                self.assertFalse(evaluated.summary["fit_ready"])
                self.assertFalse(evaluated.summary["identify_ready"])
                statistic_blocks = [
                    item for item in evaluated.modality_evaluations["transcriptomics"].report.residuals
                    if item.kind == "omics_statistics"
                ]
                self.assertTrue(all(item.status is cw.TestStatus.PASS for item in statistic_blocks))


if __name__ == "__main__":
    unittest.main()


class CalibrationUnitConversionTests(unittest.TestCase):
    """The response product must be converted to the declared output unit."""

    def _simulation(self):
        return {
            "states": {M_REF: np.asarray([[1.0]])},
            "axes": ("sample", "entity"),
            "coordinates": {"sample": ("s1",), "entity": ("M",)},
            "units": {M_REF: "mM"},
        }

    def _calibration(self, calibration_id, response_unit, scale):
        return cw.ObservationCalibration(
            calibration_id, "1", (M_REF,), "mM", "molecule", response_unit,
            {M_REF: scale}, {"evidence_level": "declared_hypothesis"},
        )

    def test_equivalent_calibrations_give_the_same_mean_and_likelihood(self):
        kernel = cw.poisson_count_kernel("cal", (M_REF,), observed_axes=("sample", "entity"))
        per_mM = self._calibration("per-mM", "molecule/mM", 1000.0)
        per_uM = self._calibration("per-uM", "molecule/uM", 1.0)
        observed = {
            "values": np.asarray([[7]]), "axes": ("sample", "entity"), "unit": "molecule",
            "missing_mask": np.zeros((1, 1), dtype=bool),
        }

        calibrated_mM = cw.calibrate_observation_simulation(per_mM, kernel, self._simulation())
        calibrated_uM = cw.calibrate_observation_simulation(per_uM, kernel, self._simulation())

        np.testing.assert_allclose(calibrated_mM["states"][M_REF], [[1000.0]])
        np.testing.assert_allclose(calibrated_uM["states"][M_REF], [[1000.0]])
        self.assertAlmostEqual(
            cw.log_prob(kernel, observed, calibrated_mM).total,
            cw.log_prob(kernel, observed, calibrated_uM).total,
            places=12,
        )

    def test_response_per_uM_is_not_silently_treated_as_per_mM(self):
        kernel = cw.poisson_count_kernel("cal", (M_REF,), observed_axes=("sample", "entity"))
        per_uM = self._calibration("per-uM", "molecule/uM", 1.0)
        calibrated = cw.calibrate_observation_simulation(per_uM, kernel, self._simulation())
        self.assertGreater(float(calibrated["states"][M_REF][0, 0]), 1.0)


class CachedLikelihoodEvidenceTests(E3ContractCase):
    """A cached LogProb may only be reused against the evidence it was computed from."""

    def _modality(self, name="transcriptomics"):
        bundle = self.case.bundle
        modality_bundle = bundle.bundles[name]
        return bundle, modality_bundle, bundle.calibrations[name]

    def _cached(self, name="transcriptomics", scale=1.0):
        bundle, modality_bundle, calibration = self._modality(name)
        simulation = dict(self.case.simulations[name])
        simulation["states"] = {ref: value * scale for ref, value in simulation["states"].items()}
        calibrated = cw.calibrate_observation_simulation(
            calibration, modality_bundle.binding.kernel, simulation,
        )
        return cw.log_prob(modality_bundle.binding.kernel, modality_bundle.dataset, calibrated)

    def test_cached_likelihood_reuse_requires_the_current_simulation(self):
        bundle, _modality_bundle, _calibration = self._modality()
        cached = self._cached()

        with self.assertRaises(cw.ContractError) as caught:
            cw.evaluate_joint_omics_constraints(bundle, likelihoods={"transcriptomics": cached})
        self.assertIn("E-REF-001", {item.code for item in caught.exception.report.errors})

    def test_stale_cached_likelihood_is_rejected(self):
        bundle, _modality_bundle, _calibration = self._modality()
        stale = self._cached(scale=2.0)

        with self.assertRaises(cw.ContractError) as caught:
            cw.evaluate_joint_omics_constraints(
                bundle,
                simulations={"transcriptomics": self.case.simulations["transcriptomics"]},
                likelihoods={"transcriptomics": stale},
            )
        self.assertIn("E-REF-001", {item.code for item in caught.exception.report.errors})

    def test_matching_cached_likelihood_is_reused_without_recomputation(self):
        bundle, _modality_bundle, _calibration = self._modality()
        cached = self._cached()

        with patch("cytoweave.omics.log_prob", wraps=cw.log_prob) as mocked:
            evaluated = cw.evaluate_joint_omics_constraints(
                bundle,
                simulations={"transcriptomics": self.case.simulations["transcriptomics"]},
                likelihoods={"transcriptomics": cached},
            )
        # Only the supplied modality has latent evidence, and its cached record is reused.
        self.assertEqual(mocked.call_count, 0)
        self.assertEqual(evaluated.likelihoods["transcriptomics"].contribution_id, cached.contribution_id)

    def test_calibration_change_invalidates_a_cached_likelihood(self):
        bundle, modality_bundle, calibration = self._modality()
        cached = self._cached()
        doubled = replace(
            calibration,
            response_scales={ref: value * 2.0 for ref, value in calibration.response_scales.items()},
        )
        changed = replace(
            bundle,
            calibrations={**dict(bundle.calibrations), "transcriptomics": doubled},
        )

        with self.assertRaises(cw.ContractError) as caught:
            cw.evaluate_joint_omics_constraints(
                changed,
                simulations={"transcriptomics": self.case.simulations["transcriptomics"]},
                likelihoods={"transcriptomics": cached},
            )
        self.assertIn("E-REF-001", {item.code for item in caught.exception.report.errors})
