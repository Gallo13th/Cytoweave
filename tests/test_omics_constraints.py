from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import cytoweave as cw
from tests import test_data as data_tests


ROOT = Path(__file__).resolve().parents[1]


class OmicsConstraintTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="omics-constraints-", dir=ROOT / "working")
        self.directory = Path(self.temporary.name)
        self.factory = data_tests.CountDataTests()
        arrays = data_tests.default_arrays()
        arrays["values"] = np.asarray([[0], [1], [2], [5]], dtype=np.int64)
        arrays["missing_mask"] = np.asarray([[False], [False], [True], [False]])
        arrays["missing_reason"] = np.asarray("synthetic QC exclusion")
        self.binding = self.factory.make_binding(self.directory / "counts.npz", arrays=arrays)
        self.dataset = cw.load_count_data(self.binding, self.directory / "counts.npz")

    def tearDown(self):
        self.temporary.cleanup()

    def prediction(self, values=None):
        if values is None:
            values = self.dataset.values
        return {
            "counts": {
                "values": np.asarray(values),
                "axes": self.dataset.axes,
                "coordinates": dict(self.dataset.coordinates),
                "missing_mask": self.dataset.missing_mask,
            }
        }

    def simulation(self):
        return {
            "states": {"X": np.maximum(self.dataset.values, 10)},
            "axes": ("cell", "gene"),
            "units": {"X": "molecule"},
            "parameter_bindings": {"q": 0.25},
        }

    def test_injection_is_immutable_and_adds_only_constraints(self):
        problem_before = self.binding.problem
        model_before = problem_before.model
        digest_before = problem_before.problem_digest
        bundle = cw.inject_omics_constraints(
            self.binding, self.dataset,
            weights={"mean": 1.0, "variance": 2.0, "zero_proportion": 3.0},
            scales={"mean": 2.0, "variance": 4.0, "zero_proportion": 0.5},
        )
        self.assertIsInstance(bundle, cw.OmicsConstraintBundle)
        self.assertIs(bundle.binding, self.binding)
        self.assertIs(bundle.dataset, self.dataset)
        self.assertEqual(self.binding.problem.problem_digest, digest_before)
        self.assertEqual(self.binding.problem.model.model_digest, model_before.model_digest)
        self.assertEqual(self.binding.problem.model.channels, model_before.channels)
        self.assertEqual(bundle.problem.model.channels, model_before.channels)
        self.assertEqual(len(bundle.problem.model.constraints), 3)
        self.assertNotEqual(bundle.problem.problem_digest, digest_before)
        self.assertFalse(bundle.summary["fit_ready"])
        self.assertFalse(bundle.summary["soft_differentiable_fit_ready"])
        self.assertIn("cell_axis_as_physical_time", bundle.summary["disabled_claims"])

    def test_exact_aligned_counts_have_zero_masked_residuals(self):
        bundle = cw.inject_omics_constraints(self.binding, self.dataset)
        evaluated = cw.evaluate_omics_constraints(bundle, self.prediction())
        self.assertEqual(len(evaluated.report.residuals), 3)
        for block in evaluated.report.residuals:
            self.assertEqual(block.kind, "omics_statistics")
            self.assertEqual(block.axes, ("gene",))
            self.assertEqual(np.asarray(block.values).shape, (1,))
            self.assertEqual(np.asarray(block.mask).shape, (1,))
            self.assertTrue(block.mask[0])
            self.assertEqual(block.status, cw.TestStatus.PASS)
            self.assertEqual(block.values[0], 0.0)
            self.assertEqual(block.metadata["coordinates"]["gene"], ("X",))
            self.assertEqual(block.metadata["ddof"], 0)
        self.assertEqual(evaluated.objective.total, 0.0)

    def test_statistic_values_masks_scales_weights_and_provenance(self):
        bundle = cw.inject_omics_constraints(
            self.binding, self.dataset,
            weights={"mean": 2.0, "variance": 3.0, "zero_proportion": 4.0},
            scales={"mean": 2.0, "variance": 4.0, "zero_proportion": 0.5},
        )
        values = np.asarray([[2], [2], [99], [8]], dtype=np.int64)
        evaluated = cw.evaluate_omics_constraints(bundle, self.prediction(values))
        blocks = {block.metadata["statistic"]: block for block in evaluated.report.residuals}
        self.assertAlmostEqual(blocks["mean"].values[0], 2.0)
        self.assertAlmostEqual(blocks["variance"].values[0], 10.0 / 3.0)
        self.assertAlmostEqual(blocks["zero_proportion"].values[0], -1.0 / 3.0)
        self.assertAlmostEqual(blocks["mean"].metadata["observed"][0], 2.0)
        self.assertAlmostEqual(blocks["mean"].metadata["predicted"][0], 4.0)
        self.assertAlmostEqual(blocks["variance"].metadata["observed"][0], 14.0 / 3.0)
        self.assertAlmostEqual(blocks["variance"].metadata["predicted"][0], 8.0)
        self.assertEqual(blocks["mean"].metadata["observed_n_valid"][0], 3)
        self.assertEqual(blocks["mean"].metadata["predicted_n_valid"][0], 3)
        self.assertEqual(blocks["mean"].scale, 2.0)
        self.assertEqual(blocks["variance"].scale, 4.0)
        self.assertEqual(blocks["zero_proportion"].scale, 0.5)
        self.assertAlmostEqual(evaluated.objective.soft_terms["obs_omics_mean"], 2.0)
        self.assertAlmostEqual(evaluated.objective.soft_terms["obs_omics_variance"], 25.0 / 12.0)
        self.assertAlmostEqual(evaluated.objective.soft_terms["obs_omics_zero_proportion"], 16.0 / 9.0)
        spec = bundle.problem.model.constraints[0]
        self.assertEqual(spec.provenance["dataset_sha256"], self.dataset.file_sha256)
        self.assertEqual(spec.semantics["ddof"], 0)

    def test_missing_prediction_is_not_a_zero_residual(self):
        bundle = cw.inject_omics_constraints(self.binding, self.dataset)
        evaluated = cw.evaluate_omics_constraints(bundle)
        self.assertTrue(all(block.status is cw.TestStatus.NOT_TESTABLE for block in evaluated.report.residuals))
        self.assertEqual(evaluated.objective.soft_terms, {})
        self.assertEqual(evaluated.objective.total, 0.0)
        self.assertEqual(set(evaluated.objective.excluded), set(bundle.constraint_ids))

    def test_conditional_likelihood_enters_objective_exactly_once(self):
        bundle = cw.inject_omics_constraints(self.binding, self.dataset)
        with patch("cytoweave.omics.log_prob", wraps=cw.log_prob) as mocked:
            evaluated = cw.evaluate_omics_constraints(
                bundle, self.prediction(), simulation=self.simulation(),
            )
        self.assertEqual(mocked.call_count, 1)
        self.assertIsInstance(evaluated.likelihood, cw.LogProb)
        self.assertEqual(evaluated.summary["likelihood_evaluation_count"], 1)
        self.assertEqual(evaluated.summary["likelihood_route_count_in_objective"], 1)
        self.assertEqual(evaluated.objective.likelihood_term, -evaluated.likelihood.total)
        self.assertEqual(evaluated.objective.total, -evaluated.likelihood.total)
        self.assertEqual(set(evaluated.objective.soft_terms), set(bundle.constraint_ids))
        self.assertTrue(all(value == 0.0 for value in evaluated.objective.soft_terms.values()))
        self.assertTrue(all(block.kind == "omics_statistics" for block in evaluated.report.residuals))
        # A cached record may be reused only together with its own latent evidence.
        with patch("cytoweave.omics.log_prob", wraps=cw.log_prob) as mocked_reuse:
            reused = cw.evaluate_omics_constraints(
                bundle, self.prediction(), simulation=self.simulation(), likelihood=evaluated.likelihood,
            )
        self.assertEqual(mocked_reuse.call_count, 0)
        self.assertEqual(reused.likelihood.contribution_id, evaluated.likelihood.contribution_id)
        with self.assertRaises(cw.ContractError):
            cw.evaluate_omics_constraints(bundle, self.prediction(), likelihood=evaluated.likelihood)

    def test_non_log_prob_cached_likelihood_is_a_contract_error(self):
        bundle = cw.inject_omics_constraints(self.binding, self.dataset)
        with self.assertRaises(cw.ContractError) as caught:
            cw.evaluate_omics_constraints(
                bundle, self.prediction(), simulation=self.simulation(), likelihood=object(),
            )
        self.assertIn("E-SCHEMA-001", {item.code for item in caught.exception.report.errors})

    def test_explicit_statistics_require_exact_axes_and_coordinates(self):
        bundle = cw.inject_omics_constraints(self.binding, self.dataset, statistics=("mean",))
        observed = cw.observed_omics_statistics(self.dataset)
        declaration = {
            "statistics": {
                "mean": {
                    "values": observed["statistics"]["mean"],
                    "axes": observed["axes"],
                    "coordinates": observed["coordinates"],
                }
            }
        }
        evaluated = cw.evaluate_omics_constraints(bundle, declaration)
        self.assertEqual(evaluated.report.residuals[0].status, cw.TestStatus.PASS)

        wrong_axes = {"statistics": {"mean": {**declaration["statistics"]["mean"], "axes": ("cell",)}}}
        self.assertEqual(
            cw.evaluate_omics_constraints(bundle, wrong_axes).report.residuals[0].status,
            cw.TestStatus.NOT_TESTABLE,
        )
        wrong_coordinates = {
            "statistics": {
                "mean": {**declaration["statistics"]["mean"], "coordinates": {"gene": ("other",)}}
            }
        }
        self.assertEqual(
            cw.evaluate_omics_constraints(bundle, wrong_coordinates).report.residuals[0].status,
            cw.TestStatus.NOT_TESTABLE,
        )

    def test_partial_or_misaligned_prediction_evidence_is_untestable(self):
        bundle = cw.inject_omics_constraints(self.binding, self.dataset)
        observed = cw.observed_omics_statistics(self.dataset)
        only_mean = {
            "statistics": {
                "mean": {
                    "values": observed["statistics"]["mean"], "axes": observed["axes"],
                    "coordinates": observed["coordinates"],
                }
            }
        }
        report = cw.evaluate_omics_constraints(bundle, only_mean).report
        self.assertEqual(report.residuals[0].status, cw.TestStatus.PASS)
        self.assertEqual(report.residuals[1].status, cw.TestStatus.NOT_TESTABLE)
        self.assertEqual(report.residuals[2].status, cw.TestStatus.NOT_TESTABLE)

        wrong = self.prediction()
        wrong["counts"]["coordinates"] = {"cell": tuple(reversed(self.dataset.coordinates["cell"])), "gene": ("X",)}
        self.assertTrue(all(
            block.status is cw.TestStatus.NOT_TESTABLE
            for block in cw.evaluate_omics_constraints(bundle, wrong).report.residuals
        ))

    def test_fully_masked_group_does_not_pass_with_zero(self):
        arrays = data_tests.default_arrays()
        arrays["missing_mask"] = np.ones(arrays["values"].shape, dtype=bool)
        arrays["missing_reason"] = np.asarray("all synthetic entries excluded")
        path = self.directory / "masked.npz"
        binding = self.factory.make_binding(path, arrays=arrays)
        dataset = cw.load_count_data(binding, path)
        bundle = cw.inject_omics_constraints(binding, dataset)
        prediction = {
            "counts": {
                "values": dataset.values, "axes": dataset.axes,
                "coordinates": dict(dataset.coordinates), "missing_mask": dataset.missing_mask,
            }
        }
        evaluated = cw.evaluate_omics_constraints(bundle, prediction)
        self.assertTrue(all(block.status is cw.TestStatus.NOT_TESTABLE for block in evaluated.report.residuals))
        self.assertEqual(evaluated.objective.total, 0.0)

    def fpe_evidence(self):
        grid = np.linspace(-1.0, 1.0, 5)
        density = np.ones((2, 5))
        zeros = np.zeros_like(density)
        return {
            "density": density, "grid": grid, "time_derivatives": zeros,
            "drift": zeros, "diffusion": zeros, "source_rate": zeros,
            "nonlocal_rate": zeros, "measure": "number_density",
        }

    def test_untimed_and_pseudotime_fpe_are_gated_even_with_arrays(self):
        bindings = [("untimed", self.binding, self.dataset)]
        arrays = data_tests.default_arrays()
        path = self.directory / "pseudotime.npz"
        binding = self.factory.make_binding(
            path, arrays=arrays,
            time={
                "kind": "pseudotime", "values_ref": "cell", "unit": None, "origin": None,
                "pseudotime_model_ref": "synthetic-pseudo-v1", "algorithm": "synthetic",
                "input_modality": "scrna_seq", "direction": "forward", "version": "1",
            },
        )
        bindings.append(("pseudotime", binding, cw.load_count_data(binding, path)))
        for name, current_binding, dataset in bindings:
            with self.subTest(name=name):
                fpe = cw.fpe_number_density_residual(f"{name}_fpe", hardness="TEST")
                bundle = cw.inject_omics_constraints(current_binding, dataset, fpe_constraint=fpe)
                prediction = {
                    "counts": {
                        "values": dataset.values, "axes": dataset.axes,
                        "coordinates": dict(dataset.coordinates), "missing_mask": dataset.missing_mask,
                    }
                }
                evaluated = cw.evaluate_omics_constraints(bundle, prediction, result=self.fpe_evidence())
                block = evaluated.report.by_id(f"{name}_fpe")
                self.assertEqual(block.status, cw.TestStatus.NOT_TESTABLE)
                self.assertIn("physical-time", block.metadata["reason"])
                self.assertIsNotNone(evaluated.summary["time_gate_reason"])

    def test_physical_time_does_not_turn_cells_into_trajectory_or_enable_fit(self):
        arrays = data_tests.default_arrays(observed_axes=("time", "cell", "gene"))
        path = self.directory / "physical.npz"
        binding = self.factory.make_binding(
            path, arrays=arrays, observed_axes=("time", "cell", "gene"),
            time={"kind": "physical", "values_ref": "time", "unit": "hour", "origin": "synthetic_start"},
        )
        dataset = cw.load_count_data(binding, path)
        bundle = cw.inject_omics_constraints(binding, dataset)
        self.assertEqual(dataset.axes, ("time", "cell", "gene"))
        self.assertEqual(bundle.problem.model.constraints[0].semantics["residual_axes"], ("time", "gene"))
        self.assertEqual(bundle.problem.model.constraints[0].semantics["reduce_axes"], ("cell",))
        self.assertFalse(bundle.summary["fit_ready"])
        self.assertFalse(dataset.readiness.fit_ready)
        prediction = {
            "counts": {
                "values": dataset.values, "axes": dataset.axes,
                "coordinates": dict(dataset.coordinates), "missing_mask": dataset.missing_mask,
            }
        }
        evaluated = cw.evaluate_omics_constraints(bundle, prediction)
        self.assertTrue(all(block.status is cw.TestStatus.PASS for block in evaluated.report.residuals))
        self.assertIsNone(evaluated.summary["time_gate_reason"])

    def test_duplicate_contribution_and_dataset_binding_mismatch_are_rejected(self):
        bundle = cw.inject_omics_constraints(self.binding, self.dataset)
        repeated = cw.inject_omics_constraints(self.binding, self.dataset)
        self.assertEqual(repeated.problem.problem_digest, bundle.problem.problem_digest)
        self.assertEqual(len(repeated.problem.model.constraints), 3)
        with self.assertRaises(cw.ContractError) as duplicate:
            cw.add_constraint(bundle.problem.model, bundle.problem.model.constraints[0])
        self.assertEqual(duplicate.exception.report.errors[0].code, "E-REF-001")

        path = self.directory / "other.npz"
        other = self.factory.make_binding(path)
        with self.assertRaises(cw.ContractError) as mismatch:
            cw.inject_omics_constraints(other, self.dataset)
        self.assertEqual(mismatch.exception.report.errors[0].code, "E-REF-001")


if __name__ == "__main__":
    unittest.main()
